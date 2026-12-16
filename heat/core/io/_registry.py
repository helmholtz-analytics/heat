"""Maps file extensions onto the functions that read and write them.

Each format module registers itself here, so that :func:`heat.core.io.io.load` and
:func:`heat.core.io.io.save` can dispatch on the file extension without knowing about
any format in particular. Formats register even when the third-party library they need
is missing, so that loading a recognized extension reports the missing dependency rather
than claiming the extension is unknown.
"""

from __future__ import annotations

import dataclasses
import os
from typing import Callable, Dict, FrozenSet, Iterable, List, Literal, Optional, Union, overload

from .._config import OPTIONAL_DEPENDENCIES, is_installed, optional_import, require_dependency
from ..dndarray import DNDarray


Loader = Callable[..., DNDarray]
Saver = Callable[..., None]

__all__: List[str] = []


@dataclasses.dataclass(frozen=True)
class FormatSpec:
    """
    Describes one file format Heat can read and/or write.

    Parameters
    ----------
    name : str
        Short name of the format, e.g. ``"hdf5"``.
    extensions : FrozenSet[str]
        File extensions claimed by this format, including the leading dot.
    dependency : str, optional
        Import name of the third-party package the format needs, if any.
    loader : Callable[..., DNDarray], optional
        Reads a file of this format. ``None`` if the format cannot be read.
    saver : Callable[..., None], optional
        Writes a file of this format. ``None`` if the format cannot be written.

    Examples
    --------
    >>> spec = ht.io.registered_formats()["hdf5"]
    >>> spec.dependency
    'h5py'
    >>> sorted(spec.extensions)
    ['.h5', '.hdf5']
    """

    name: str
    extensions: FrozenSet[str]
    dependency: Optional[str] = None
    loader: Optional[Loader] = None
    saver: Optional[Saver] = None


_REGISTRY: Dict[str, FormatSpec] = {}


def register_format(
    name: str,
    extensions: Iterable[str],
    dependency: Optional[str] = None,
    loader: Optional[Loader] = None,
    saver: Optional[Saver] = None,
) -> FormatSpec:
    """
    Registers a file format, and returns the resulting specification.

    Parameters
    ----------
    name : str
        Short name of the format, e.g. ``"hdf5"``.
    extensions : Iterable[str]
        File extensions claimed by this format, including the leading dot. Matched
        case-insensitively.
    dependency : str, optional
        Import name of the third-party package the format needs, if any.
    loader : Callable[..., DNDarray], optional
        Reads a file of this format.
    saver : Callable[..., None], optional
        Writes a file of this format, with the data as first argument. It is also bound
        as the method ``DNDarray.save_<name>``, if ``dependency`` is installed. Otherwise
        a method bound by a previous registration of ``name`` is removed.

    Returns
    -------
    FormatSpec
        The registered specification.

    Raises
    ------
    ValueError
        If one of the extensions is already claimed by a different format.

    Examples
    --------
    Registering a loader makes the extension available to :func:`~heat.core.io.load`:

    >>> import numpy as np
    >>> def load_txt(path, **kwargs):
    ...     return ht.array(np.loadtxt(path), **kwargs)
    >>> spec = ht.io.register_format("txt", [".txt"], loader=load_txt)
    >>> ht.load("data.txt", split=0)
    DNDarray([1., 2., 3.], dtype=ht.float64, device=cpu:0, split=0)
    """
    spec = FormatSpec(name, frozenset(ext.lower() for ext in extensions), dependency, loader, saver)
    for other in _REGISTRY.values():
        if other.name != name and other.extensions & spec.extensions:
            raise ValueError(
                f"cannot register format {name!r}: extensions "
                f"{sorted(other.extensions & spec.extensions)} are already claimed by "
                f"format {other.name!r}"
            )
    previous = _REGISTRY.get(name)
    _REGISTRY[name] = spec
    method = f"save_{name}"
    if saver is not None and (dependency is None or is_installed(dependency)):
        setattr(DNDarray, method, saver)
    elif (
        previous is not None
        and previous.saver is not None
        and vars(DNDarray).get(method) is previous.saver
    ):
        # the method bound by the previous registration would bypass the new one
        delattr(DNDarray, method)
    return spec


def registered_formats() -> Dict[str, FormatSpec]:
    """
    Returns a copy of the format registry, keyed by format name.

    Returns
    -------
    Dict[str, FormatSpec]
        The specification of every registered format.

    Examples
    --------
    >>> sorted(ht.io.registered_formats())
    ['csv', 'hdf5', 'netcdf', 'zarr']
    """
    return dict(_REGISTRY)


def registered_extensions() -> FrozenSet[str]:
    """
    Returns every file extension claimed by a registered format.

    Returns
    -------
    FrozenSet[str]
        The extensions, including the leading dot.

    Examples
    --------
    >>> sorted(ht.io.registered_extensions())
    ['.csv', '.h5', '.hdf5', '.nc', '.nc4', '.zarr']
    """
    return (
        frozenset().union(*(spec.extensions for spec in _REGISTRY.values()))
        if _REGISTRY
        else frozenset()
    )


def supports(name: str) -> bool:
    """
    Returns ``True`` if ``name`` is usable, ``False`` otherwise.

    ``name`` is either a registered format (``"hdf5"``, ``"netcdf"``, ``"zarr"``,
    ``"csv"``, ...) or the import name of one of Heat's optional dependencies
    (``"h5py"``, ``"pandas"``, ...). This supersedes the per-format ``supports_*()``
    functions. A dependency that is installed but fails to import is not usable.

    Parameters
    ----------
    name : str
        Name of a registered format or of an optional dependency.

    Returns
    -------
    bool
        For a format, whether it can be read or written and its dependency, if any, can
        be imported; for a dependency, whether it can be imported.

    Raises
    ------
    ValueError
        If ``name`` is neither.

    Examples
    --------
    >>> ht.io.supports("hdf5")
    True
    """
    spec = _REGISTRY.get(name)
    if spec is not None:
        return (spec.loader is not None or spec.saver is not None) and (
            spec.dependency is None or optional_import(spec.dependency) is not None
        )
    if name in OPTIONAL_DEPENDENCIES:
        return optional_import(name) is not None
    raise ValueError(
        f"unknown format or dependency {name!r}; known formats are {sorted(_REGISTRY)}"
    )


def available_formats() -> Dict[str, bool]:
    """
    Returns every registered format, mapped to whether it is currently usable.

    Returns
    -------
    Dict[str, bool]
        Whether each registered format can be read or written, see :func:`supports`.

    Examples
    --------
    >>> ht.io.available_formats()
    {'csv': True, 'hdf5': True, 'netcdf': True, 'zarr': False}
    """
    return {name: supports(name) for name in _REGISTRY}


@overload
def handler_for_path(path: str, direction: Literal["load"]) -> Loader: ...
@overload
def handler_for_path(path: str, direction: Literal["save"]) -> Saver: ...


def handler_for_path(path: str, direction: Literal["load", "save"]) -> Union[Loader, Saver]:
    """
    Returns the function that loads or saves files with the extension of ``path``.

    Parameters
    ----------
    path : str
        Path whose extension selects the format. A trailing slash is ignored.
    direction : {"load", "save"}
        Whether the loader or the saver of the format is requested.

    Returns
    -------
    Callable
        The loader or saver of the format.

    Raises
    ------
    ValueError
        If no registered format claims the extension, or the format does not support
        ``direction``.
    RuntimeError
        If the format's optional dependency cannot be imported.
    """
    extension = os.path.splitext(os.path.normpath(path))[1].strip().lower()
    spec = next((spec for spec in _REGISTRY.values() if extension in spec.extensions), None)
    if spec is None:
        raise ValueError(f"Unsupported file extension {extension}")
    if spec.dependency is not None:
        require_dependency(spec.dependency)
    handler = spec.loader if direction == "load" else spec.saver
    if handler is None:
        verb = "loading" if direction == "load" else "saving"
        raise ValueError(f"the {spec.name} format does not support {verb}")
    return handler
