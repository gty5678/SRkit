import sys
from multiprocessing import freeze_support

if __name__ == "__main__":
    freeze_support()
    if sys.argv[1:2] == ["--hat-worker"]:
        from srkit.hat_worker import main

        del sys.argv[1]
    else:
        from srkit.cli import main

    main()
