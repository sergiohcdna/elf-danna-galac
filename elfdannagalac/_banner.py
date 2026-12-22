"""Welcome banner of elf-Danna-Galac (set ELFDANNAGALAC_BANNER=0 to hide it)."""
import multiprocessing
import os
import random
import shutil
import sys
from importlib.metadata import PackageNotFoundError, version

# Pixel art: one letter per pixel, "." is transparent
ART = """
..............PPp......vv.........
.....v......PPPpp....vvv..........
...........PPPp.....vv............
...W......PPPp......v....CCVV.....
.........PPPpp.....Vv...CC..VV....
........PPPPpp.....V....CW...VV...
........PPYPPpp.....V...WWW...V...
.......PPYYYPpp.....VV...WC....V..
.Y....PPPPYPPpp......VV..CC...vV..
......PPPPPPPPpp......VVCC....v...
.....YYYYYYYYYYY.............vv...
..PPPPPPPPPPPPPPPPP........vvv....
.ppppppppppppppppppp......vv......
.....HHHHHHHHHHH......BBB.........
.SS..HHHHHHSSSHH..SS...b..........
..SSSSHSSSSSSSHSSSS....B..........
...SsSHSESSSESHSsS.....B..........
....SSHSESSSESHSS......B.....Y....
.....HHsSRRRSsHH....C..B..........
.....HHSSSSSSSHH.......b..........
.....HHGGsssggHH.......B........v.
.....HGGGGYGGggH.......B..........
.....HGGGYCYGggH.......B....W.....
.....HGGGGYGGGgggggggSSSS.........
.....HGGGGGGGGGGGGGGGSSSS.........
....GHGGGGGGGGGGGGGG...B..........
....GGGGGGGGGGGgg......B..........
...YYYYYYYYYYYYYYY.....B.......C..
...GGGGGGGGGGGGGgg.....B...v......
..GGGGGGGGGGGGGGGgg....b..........
..GGGGGGGGGGGGGGGgg....B..........
..ggggggggggggggggg....B..........
"""

# Letter -> xterm 256-colour code
PALETTE = {
    "P": 55, "p": 98, "Y": 220, "H": 130, "S": 223, "s": 216, "E": 17,
    "R": 204, "G": 29, "g": 36, "B": 94, "b": 136, "C": 123, "V": 75,
    "v": 63, "W": 231,
}

# Used when there are no colours, e.g. in the log file of a batch job
PLAIN = r"""
             __/|           .  *
     *      /  /        .-~~~-.
           / * \       /  .-.  \   .
       ___/_____\___  |  ( @  ) |
   .  '-./ o   o \.-'  \  `-'  /
       \_\   u   /_/    `-...-'  *
          |`---'|          |
     *   /|  *  |\_________|_
        / |     |__________|_)   .
       /__|_____|          |
"""

SPELLS = (
    "Lighting the staff with CMB photons...",
    "Summoning electrons from the dark halo...",
    "Untangling the turbulent magnetic field...",
    "Counting subhalos hidden in the mist...",
    "Whispering to WIMPs. They rarely answer...",
    "Searching the ruins for DM-RELICs...",
)


def _paint(top, bottom):
    """Draw two vertically stacked pixels as one character."""
    up, down = PALETTE.get(top), PALETTE.get(bottom)
    if up is None and down is None:
        return " "
    if up is None:
        return f"\033[38;5;{down}m\u2584\033[0m"
    if down is None:
        return f"\033[38;5;{up}m\u2580\033[0m"
    return f"\033[38;5;{up};48;5;{down}m\u2580\033[0m"


def _use_colour(stream):
    if "NO_COLOR" in os.environ or os.environ.get("TERM") == "dumb":
        return False
    if "utf" not in (getattr(stream, "encoding", None) or "").lower():
        return False
    return stream.isatty() or "ipykernel" in sys.modules


def get_banner(colour=True, width=80):
    """Return the welcome banner as a string."""
    try:
        release = "v" + version("elfdannagalac")
    except PackageNotFoundError:
        release = ""
    # Own generator: never touches the random state of the simulations
    spell = random.Random(os.urandom(8)).choice(SPELLS)
    text = [
        f"Initializing elf-Danna-Galac {release}".rstrip(),
        "",
        "ELectron Flux induced by",
        "Dark matter ANNihilation And decay in",
        "the GALAxy and Clusters of galaxies",
        "",
        spell,
    ]
    if not colour:
        return "\n".join([PLAIN.strip("\n"), ""] + ["  " + t for t in text]) + "\n"

    text[0] = f"\033[1;38;5;98m{text[0]}\033[0m"
    text[-1] = f"\033[3;38;5;36m{text[-1]}\033[0m"
    rows = ART.split()
    art = ["".join(map(_paint, a, b)) for a, b in zip(rows[::2], rows[1::2])]
    if width < 80:
        return "\n".join(art + [""] + text) + "\n"
    side = [""] * 5 + text + [""] * len(art)
    return "\n".join(f"{a}  {t}".rstrip() for a, t in zip(art, side)) + "\n"


def show_banner(stream=None):
    """Print the banner; a decoration must never stop a simulation."""
    if os.environ.get("ELFDANNAGALAC_BANNER", "1") == "0":
        return
    if multiprocessing.current_process().name != "MainProcess":
        return  # worker process: the main one already said hello
    stream = stream or sys.stderr
    try:
        width = shutil.get_terminal_size().columns
        print(get_banner(_use_colour(stream), width), file=stream, flush=True)
    except Exception:
        pass
