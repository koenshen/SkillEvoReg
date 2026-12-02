"""Train SkillEvoReg on the fixed BIRD benchmark and evaluate one frozen skill."""
from run_searchqa_fixed import main as run_fixed


def main():
    run_fixed("bird")


if __name__ == "__main__":
    main()
