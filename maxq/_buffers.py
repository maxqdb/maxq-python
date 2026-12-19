"""Array formats, mode identifiers and Python buffer access."""

import ctypes
import array
import sys

ADVANTAGE_KIND_CODES = {
    "grpo": 0,
    "dr_grpo": 1,
    "drgrpo": 1,
    "rloo": 2,
    "gspo": 3,
    "reinforce_pp": 4,
    "reinforce++": 4,
    "reinforcepp": 4,
    "dapo": 5,
}
IS_MODE_CODES = {
    "none": 0,
    "token_tis": 1,
    "seq_tis": 2,
    "gspo_seq": 3,
    "ice_pop": 4,
    "icepop": 4,
    "mis_token": 5,
    "mis_seq": 6,
    "cispo": 7,
}
RS_MODE_CODES = {"none": 0, "geo_rs": 1, "k3_rs": 2}
_LITTLE_ENDIAN = sys.byteorder == "little"
_U16_CODE = "H"
_F32_CODE = "f"
_F64_CODE = "d"
_U32_CODE = "I" if array.array("I").itemsize == 4 else "L"
_U64_CODE = "Q" if array.array("Q").itemsize == 8 else "L"
_VP = ctypes.c_void_p


class _PyBuffer(ctypes.Structure):
    _fields_ = [("buf", _VP), ("obj", _VP), ("len", ctypes.c_ssize_t), ("pad", ctypes.c_byte * 128)]


_py_get_buffer = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.py_object, _VP, ctypes.c_int)(
    ("PyObject_GetBuffer", ctypes.pythonapi)
)
_py_release_buffer = ctypes.PYFUNCTYPE(None, _VP)(("PyBuffer_Release", ctypes.pythonapi))
