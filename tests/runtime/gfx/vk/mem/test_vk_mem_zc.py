"""When the zero-copy pools say the GPU may read the game's own pages (runtime/gfx/vk/mem/vk_mem_zc.c vk_mem_zero_copy,
MKW_UDMABUF), cut from the source. The snapshot copies the storage and vertex buffers the game rewrites only while they
do (vk_usnap.c copy_max):

- not without the switch;
- with it, from the start: the first pools come with the first submissions;
- after an arena was refused (its `dead`), as long as a pool of an earlier arena is in use: the copy stopped at the
  refusal, and the GPU went on reading those pools while the game rewrote them (27/12/2026).

Usage: uv run pytest tests/runtime/gfx/vk/mem/test_vk_mem_zc.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

import srccut

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "runtime/gfx/vk/mem/vk_mem_zc.c"

HARNESS = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { int on; } VkCtx;
static VkCtx ctx;
static VkCtx *vk_ctx(void) { return &ctx; }
static int zc_on(const VkCtx *c) { return c->on; }
static int dead;
static int64_t live_n;

#include "zc.inc"

int main(int argc, char **argv) {   // the switch, an arena refused, pools in use
    (void)argc;
    ctx.on = atoi(argv[1]), dead = atoi(argv[2]), live_n = atoi(argv[3]);
    printf("%d\n", vk_mem_zero_copy());
    return 0;
}
"""


@pytest.fixture(scope="module")
def exe(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cut = srccut.function(SOURCE, "int vk_mem_zero_copy(void)")
    return srccut.build(tmp_path_factory.mktemp("zc"), HARNESS, {"zc.inc": cut})


@pytest.mark.parametrize(
    ("on", "refused", "pools", "says"),
    [(0, 0, 0, "0"), (1, 0, 0, "1"), (1, 0, 5, "1"), (1, 1, 5, "1"), (1, 1, 0, "0")],
)
def test_the_gpu_reads_the_games_pages(exe: Path, on: int, refused: int, pools: int, says: str) -> None:
    r = srccut.run(exe, str(on), str(refused), str(pools))
    assert r.returncode == 0 and r.stdout.strip() == says, r.stdout + r.stderr
