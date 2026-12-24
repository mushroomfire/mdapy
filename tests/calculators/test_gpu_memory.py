"""What a computation on the GPU says when the device has too little memory,
without a GPU; tests/cuda/test_dynamics.py fills a real one."""

import pytest

from mdapy.calculators import _gpu

DEVICE = (
    "the GPU ran out of memory: 9.0 MiB were asked for, and 1.0 of its 2.0 MiB are free"
)


@pytest.mark.parametrize(
    "said, expected",
    [(DEVICE, DEVICE + ". Fewer atoms"), ("Unable to allocate 9 MiB", None)],
)
def test_only_the_memory_of_the_device_gets_advice(said, expected):
    @_gpu.advised
    def compute(size, *, twice=False):
        if size > 1:
            raise MemoryError(said)
        return 2 * size if twice else size

    assert compute(1, twice=True) == 2
    with pytest.raises(MemoryError) as caught:
        compute(2)
    if expected is None:
        assert str(caught.value) == said
    else:
        assert str(caught.value).startswith(expected)
