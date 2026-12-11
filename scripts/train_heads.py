"""Train the action heads: who acts on the ball next, what they do, and when.

By default the saved model given by --base is frozen and only the heads are trained, so its
position forecasts stay exactly as they were. With --joint a fresh model with the base run's
settings is trained on positions and actions together instead.

Scores are on the validation matches, against simple rules scored on the same windows.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from soccer_forecast.actions import (
    ActionHeads,
    BallHead,
    ball_loss,
    head_loss,
    likely_path,
    load_labelled_graphs,
    predict_actions,
    predict_ball,
    score_actions,
    score_ball,
    usual_what,
)
from soccer_forecast.data import TRAIN_MATCHES, VAL_MATCHES
from soccer_forecast.graphs import mirror, neighbor_count, swap_ends, window_settings
from soccer_forecast.metrics import score_matches
from soccer_forecast.model import build_model, load_trained, paths_loss


def parse_args() -> argparse.Namespace:
    """Read the run's settings from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True,
                        help="a trained run: its model is frozen, or with --joint its settings "
                        "are reused")
    parser.add_argument("--name", required=True, help="the folder this run is saved in")
    parser.add_argument("--joint", action="store_true",
                        help="train a fresh model on positions and actions together")
    parser.add_argument("--last-touch", action="store_true",
                        help="also tell the heads who made the latest event, what it was and "
                        "how long ago")
    parser.add_argument("--ball", action="store_true", help="also forecast the ball's path")
    parser.add_argument("--paths", type=int, default=None,
                        help="with --joint, paths forecast per player (default: the base run's)")
    parser.add_argument("--rounds", type=int, default=0,
                        help="extra rounds of messages between players that belong to the heads")
    parser.add_argument("--epochs", type=int, default=None,
                        help="default: 4 for heads on a frozen model, the base run's with --joint")
    parser.add_argument("--stride", type=int, default=5, help="frames between training windows")
    parser.add_argument("--action-weight", type=float, default=1.0,
                        help="with --joint, how much the action loss counts beside positions")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/actions"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def train_one_epoch(model, heads, ball_head, loader, optimizer, scheduler, args,
                    config: dict) -> float:
    """Update the heads (and with --joint the model) once on every batch; return the mean loss."""
    heads.train()
    model.train(args.joint)
    losses = []
    for batch in loader:
        batch = batch.to(args.device)
        if args.joint:
            if config.get("mirror") and torch.rand(()) < 0.5:
                batch = mirror(batch)
            if config.get("swap_ends") and torch.rand(()) < 0.5:
                batch = swap_ends(batch)
            h = model.encode(batch)
            loss = paths_loss(*model.read_paths(h, batch), batch, config["loss"], model.fine > 1)
            loss = loss + args.action_weight * head_loss(heads(h, batch), batch)
        else:
            with torch.no_grad():
                h = model.encode(batch)
            loss = head_loss(heads(h, batch), batch)
        if ball_head is not None:
            with torch.no_grad():
                forecast = likely_path(model, h, batch)
            loss = loss + args.action_weight * ball_loss(ball_head(h, batch, forecast), batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        losses.append(loss.detach())
    return torch.stack(losses).mean().item()


def main() -> None:
    """Train the heads, score them on the validation matches, and save everything."""
    args = parse_args()
    torch.manual_seed(args.seed)
    run_dir = args.output_dir / args.name
    run_dir.mkdir(parents=True, exist_ok=True)

    base_model, config = load_trained(args.base)
    if args.joint and args.paths:
        config = {**config, "paths": args.paths}
    base_scores = json.loads((args.base / "metrics.json").read_text())
    model = build_model(config) if args.joint else base_model
    model = model.to(args.device)
    for parameter in model.parameters():
        parameter.requires_grad_(args.joint)
    epochs = args.epochs or (config["epochs"] if args.joint else 4)
    heads = ActionHeads(config["hidden_size"], model.n_future, args.last_touch, args.rounds,
                        model.rate).to(args.device)
    ball_head = None
    if args.ball:
        ball_head = BallHead(config["hidden_size"], model.n_future, args.last_touch)
        ball_head = ball_head.to(args.device)

    started = time.time()
    k, hold_ball = neighbor_count(config["neighbors"]), config["ball"] == "held"
    windows = window_settings(config)
    train_graphs = load_labelled_graphs(TRAIN_MATCHES, k, hold_ball, stride=args.stride, **windows)
    val_graphs = {m: load_labelled_graphs([m], k, hold_ball, **windows) for m in VAL_MATCHES}
    all_val = [graph for graphs in val_graphs.values() for graph in graphs]
    # One window a second of the training matches, for the rules that what and when must beat.
    train_sample = train_graphs[::max(25 // args.stride, 1)]
    loader = DataLoader(train_graphs, batch_size=args.batch_size, shuffle=True)
    print(f"{len(train_graphs)} training windows, {len(all_val)} validation windows, loaded in "
          f"{time.time() - started:.0f} s; device {args.device}", flush=True)

    trained = [*heads.parameters(), *(model.parameters() if args.joint else []),
               *(ball_head.parameters() if args.ball else [])]
    optimizer = torch.optim.Adam(trained, lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(loader))
    settings = {**{key: str(value) if isinstance(value, Path) else value
                   for key, value in vars(args).items()}, "epochs": epochs, "base_config": config}
    (run_dir / "config.json").write_text(json.dumps(settings, indent=2))

    for epoch in range(1, epochs + 1):
        started = time.time()
        loss = train_one_epoch(model, heads, ball_head, loader, optimizer, scheduler, args,
                               config)
        model.eval()
        heads.eval()
        rows = predict_actions(model, heads, all_val, args.device)
        acting = rows["acts"] & rows["labelled"]
        line = (f"epoch {epoch:3d}  train loss {loss:.4f}  "
                f"val who top-1 {(rows['rank'][acting] == 0).mean():.3f}")
        if args.joint:
            ade = score_matches(model, val_graphs, args.device)["all"]["ade"]
            line += f"  val ADE {ade:.4f}"
        line += f"  {time.time() - started:.0f} s"
        print(line, flush=True)
        with (run_dir / "log.txt").open("a") as log:
            log.write(line + "\n")

    # The last epoch is the one kept: the learning rate has reached zero by then.
    model.eval()
    heads.eval()
    train_rows = predict_actions(model, heads, train_sample, args.device)
    acting = train_rows["acts"] & train_rows["labelled"]
    usual_step = int(np.bincount(train_rows["when"][acting]).argmax())
    scores = score_actions(predict_actions(model, heads, all_val, args.device),
                           usual_what(train_rows), usual_step)
    positions = score_matches(model, val_graphs, args.device)
    scores["positions"] = {"ade": positions["all"]["ade"], "fde": positions["all"]["fde"],
                           "base_ade": base_scores["all"]["ade"]}
    if not args.joint and abs(positions["all"]["ade"] - base_scores["all"]["ade"]) > 1e-4:
        raise SystemExit("the frozen model no longer scores as its saved run does")
    if args.ball:
        ball_head.eval()
        scores["ball"] = score_ball(predict_ball(model, ball_head, all_val, args.device))
        torch.save(ball_head.state_dict(), run_dir / "ball.pt")
    (run_dir / "metrics.json").write_text(json.dumps(scores, indent=2))
    torch.save(heads.state_dict(), run_dir / "heads.pt")
    if args.joint:
        torch.save(model.state_dict(), run_dir / "model.pt")

    who = scores["who"]
    print(f"who acts first, of {who['windows']} windows with an action: top-1 {who['top1']:.1%}, "
          f"top-3 {who['top3']:.1%}  |  rules: nearest to held ball "
          f"{who['nearest_to_held_ball']:.1%}, same player "
          f"{who['same_player_as_latest_event']:.1%}, "
          f"with latest event {who['rule_with_latest_event']:.1%}")
    for name, part in scores["who_by_latest_event"].items():
        print(f"   {name}: top-1 {part['top1']:.1%} (rule {part['rule_with_latest_event']:.1%}), "
              f"{part['windows']} windows")
    print(f"what: {scores['what']['accuracy']:.1%} (usual after the latest event "
          f"{scores['what']['usual_after_latest_event']:.1%}); who and what both right "
          f"{scores['what']['who_and_what_right']:.1%}")
    print(f"when: off by {scores['when']['error_seconds']:.2f} s (always the usual step "
          f"{scores['when']['usual_step_error_seconds']:.2f} s); something happens or not: "
          f"{scores['anything_happens_right']:.1%} right "
          f"(an action in {scores['share_with_an_action']:.1%} of windows)")
    if args.ball:
        ball = scores["ball"]
        print(f"ball, {ball['windows']} windows in play: most likely candidate "
              f"{ball['likely']['ade']:.2f} m (final {ball['likely']['fde']:.2f}), "
              "closest candidate "
              f"{ball['best']['ade']:.2f} m, plain {ball['plain']['ade']:.2f} m "
              f"(final {ball['plain']['fde']:.2f}), stays {ball['stays']['ade']:.2f} m "
              f"(final {ball['stays']['fde']:.2f}); picks the closest {ball['picks_closest']:.1%}")
    print(f"positions: val ADE {positions['all']['ade']:.4f} (base run "
          f"{base_scores['all']['ade']:.4f})  {run_dir}", flush=True)


if __name__ == "__main__":
    main()
