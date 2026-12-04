"""Featherweight entry point. Run without arguments to open the menu."""

import argparse
import os
import sys

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")


def parse_args():
    parser = argparse.ArgumentParser(description="Featherweight: one bird, three pilots.")
    parser.add_argument("--camera", type=int, default=0, help="webcam index for hand mode")
    parser.add_argument("--model", help="checkpoint (.pth) for ai mode")
    commands = parser.add_subparsers(dest="mode", metavar="mode")
    commands.add_parser("play", help="play with the spacebar")
    hand = commands.add_parser("hand", help="play with your hand and a webcam")
    hand.add_argument("--camera", type=int, default=argparse.SUPPRESS, help="webcam index")
    ai = commands.add_parser("ai", help="watch the trained agent")
    ai.add_argument("--model", default=argparse.SUPPRESS, help="checkpoint (.pth) to load")
    train = commands.add_parser("train", help="train a new agent (slow, no window)")
    train.add_argument("--episodes", type=int, default=20_000)
    train.add_argument("--birds", type=int, default=64, help="birds flying in parallel")
    args = parser.parse_args()
    if args.model and not os.path.isfile(args.model):
        parser.error(f"model not found: {args.model}")
    if args.mode == "train" and (args.episodes < 1 or args.birds < 1):
        parser.error("--episodes and --birds must be at least 1")
    return args


def main():
    args = parse_args()
    if args.mode == "train":
        from featherweight.drl.train import train
        train(args.episodes, args.birds)
        return

    import pygame
    from featherweight import menu
    from featherweight.world import WIN_HEIGHT, WIN_WIDTH

    pygame.init()
    try:
        win = pygame.display.set_mode((WIN_WIDTH, WIN_HEIGHT))
        pygame.display.set_caption("Featherweight")
        if args.mode:
            error = menu.launch(win, args.mode, args.model, args.camera)
            if error:
                sys.exit(error)
        else:
            menu.run(win, args.model, args.camera)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
