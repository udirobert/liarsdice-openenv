from liarsdice_openenv.game import LiarsDiceGame


def main():
    game = LiarsDiceGame(seed=7)
    steps = 0
    while not game.done and steps < 30:
        legal = game.legal_actions()
        action = legal[0]
        game.step(action)
        steps += 1
    print({"steps": steps, "done": game.done, "terminal": game.terminal_info})


if __name__ == "__main__":
    main()
