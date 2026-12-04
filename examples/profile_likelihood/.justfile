default: show

run:
    cargo run --release --manifest-path ../../Cargo.toml --example profile_likelihood

show: run
    uv run visualize.py

clean:
    rm -f data.json
