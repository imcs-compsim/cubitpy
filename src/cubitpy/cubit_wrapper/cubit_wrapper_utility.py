# The MIT License (MIT)
#
# Copyright (c) 2018-2026 CubitPy Authors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
"""Utility functions for the cubit wrapper."""

CUBIT_OBJECT_PREFIX = "cubitpy_object_"


def object_to_transfer_data_list(obj, object_type):
    """Return list representing the cubit object.

    The first entry is the python id of the object, the second entry is
    the string representation.
    """
    return [CUBIT_OBJECT_PREFIX + str(id(obj)), str(obj), object_type]


def cubit_object_id_to_id(object_id):
    """Return the id from a cubit object id."""
    if isinstance(object_id, str) and object_id.startswith(CUBIT_OBJECT_PREFIX):
        return int(object_id[len(CUBIT_OBJECT_PREFIX) :])
    return None


def cubit_return_list_to_id(return_list):
    """Return the id from a cubit object id."""
    if isinstance(return_list, list) and len(return_list) > 0:
        return cubit_object_id_to_id(return_list[0])
    return None


def is_base_type(obj):
    """Check if the object is of a base type that does not need conversion for
    the connection between the different python interpreters."""
    if (
        isinstance(obj, str)
        or isinstance(obj, int)
        or isinstance(obj, float)
        or isinstance(obj, type(None))
    ):
        return True
    else:
        return False
