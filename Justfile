# X001: continue a text with POTATO-B-LM (TinyStories).

set positional-arguments

default:
    @just --list

# Continue a text. Example: just complete "Once upon a time, Lily found a box." 200 0.8
complete text tokens="200" temperature="0.8" slots="on" seed="0":
    @uv run --quiet --group x001 python experiments/X001-tinystories/complete.py "$1" --tokens "$2" --temperature "$3" --slots "$4" --seed "$5"

# Same text with the slots read and not read, same seed.
compare text tokens="200" temperature="0.8" seed="0":
    @echo "=== slots on ==="
    @uv run --quiet --group x001 python experiments/X001-tinystories/complete.py "$1" --tokens "$2" --temperature "$3" --slots on --seed "$4"
    @echo
    @echo "=== slots off ==="
    @uv run --quiet --group x001 python experiments/X001-tinystories/complete.py "$1" --tokens "$2" --temperature "$3" --slots off --seed "$4"
