# Continue stories with the TinyStories models: x001 (POTATO-B-LM), x002 (content + attention bias),
# x002b (attention bias only).

set positional-arguments

default:
    @just --list

# Continue a text. Example: just complete "Once upon a time, Lily found a box." 200 0.8 on 0 x002b
# slots: on or off; x002 also takes nobias (content only) and nocontent (bias only).
complete text tokens="200" temperature="0.8" slots="on" seed="0" model="x001":
    @uv run --quiet --group x001 python experiments/X001-tinystories/complete.py "$1" --tokens "$2" --temperature "$3" --slots "$4" --seed "$5" --model "$6"

# Same text with the slots read and not read, same seed, one model.
compare text tokens="200" temperature="0.8" seed="0" model="x001":
    @echo "=== {{model}}, slots on ==="
    @uv run --quiet --group x001 python experiments/X001-tinystories/complete.py "$1" --tokens "$2" --temperature "$3" --slots on --seed "$4" --model "$5"
    @echo
    @echo "=== {{model}}, slots off ==="
    @uv run --quiet --group x001 python experiments/X001-tinystories/complete.py "$1" --tokens "$2" --temperature "$3" --slots off --seed "$4" --model "$5"

# Same text and seed through the three models, slots on.
models text tokens="200" temperature="0.8" seed="0":
    @for m in x001 x002 x002b; do echo "=== $m ==="; uv run --quiet --group x001 python experiments/X001-tinystories/complete.py "$1" --tokens "$2" --temperature "$3" --slots on --seed "$4" --model "$m"; echo; done
