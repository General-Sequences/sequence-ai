"""`python -m seq …`: the `sequence` command by another way in, whatever PATH says. It is the console script's own
entry (seq_launch), so both say the same."""
import sys

from seq_launch import main

sys.exit(main())
