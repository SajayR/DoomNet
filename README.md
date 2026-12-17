# DoomNet

We made DOOM's first level (E1M1: Hangar) run inside a neural network.

It is not a trained AI model guessing the next video frame. There is no training at all. The map, textures, enemies, physics, and 160x120 renderer are built directly into fixed neural network weights, and there is no game engine running underneath.

![DoomNet gameplay](docs/media/gameplay.gif)

[Watch the 2-minute gameplay preview](docs/media/live-play.webp)

## How it works

Every frame is one forward pass through the network:

1. Take the current game state, your keyboard/mouse input, and elapsed time.
2. Run them through fixed neural network layers (just matrix math, ReLU, and threshold neurons, even for basic arithmetic and texture lookups).
3. Get back the updated game state and the finished RGB image, then feed that state right back in for the next frame.

![Recurrent loop](docs/media/neural-loop.gif)

Everything changing in the level (player, enemies, fireballs, doors, lifts, exploding barrels, health, armor, ammo) fits in **2,456 numbers** passed from one frame to the next.

## What works

DOOM shareware 1.9, E1M1: Hangar, Hurt Me Plenty, at 160x120:
- Full map, original WAD textures, sprites, weapons (fist, pistol, shotgun), and HUD
- Zombies, imps, fireballs, exploding barrels, pickups, doors, the lift, all 3 secrets, and the exit switch
- Live play in your browser or a native desktop window

## Run it

Needs Python 3.11+ and PyTorch with a CUDA or ROCm GPU (`--device cuda` works for both).

```sh
python -m pip install -e .
python scripts/fetch_shareware.py
export TORCHINDUCTOR_CACHE_DIR="$PWD/build/inductor-cache"
export TRITON_CACHE_DIR="$PWD/build/triton-cache"
python -m doomnet build --wad assets/doom1.wad --out build/full-neural-e1m1-support --device cuda --threads 1
python -m doomnet serve --model build/full-neural-e1m1-support --device cuda --threads 1
```

Open `http://127.0.0.1:8765` and click **Start**. For a native window instead of the browser:

```sh
python -m doomnet play --model build/full-neural-e1m1-support --device cuda --threads 1 --scale 4
```

**Good to know:** Runs at ~16-17 FPS live in the browser on an RX 7900 GRE (35 ticks/s game clock). First GPU build/compile takes a while (~4 min warm startup even with caches). CPU mode works with `--device cpu --threads 4`, at ~19s per frame on a Ryzen 9 7900.

**Controls:** `WASD` move/strafe, `Left`/`Right` turn (or `--mouse`), `Shift` run, `Space`/LMB fire, `E` use doors/switches, `1`/`2`/`3` weapons, `R` restart, `P` pause, `Esc` quit/pause.

## Inspect the network

If you want to look under the hood, every build saves its full circuit layout and operation graph:

```sh
python -m doomnet inspect --model build/full-neural-e1m1-support
python -m doomnet inspect --model build/full-neural-e1m1-support --graph > build/graph.txt
```

## Credits

Original DOOM artwork, level data, and [`linuxdoom-1.10`](https://github.com/id-Software/DOOM/tree/master/linuxdoom-1.10) source reference by id Software. `fetch_shareware.py` downloads the unmodified shareware WAD from a [pinned revision](https://github.com/Doom-Utils/shareware-collection/tree/6591a922701e5769b32278e9c555b1bf93f5714c/Doom%201.9) under its original terms.
