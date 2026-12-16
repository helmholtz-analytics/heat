"""Tests for the file-format registry backing ``ht.load`` / ``ht.save`` dispatch."""

import unittest
import warnings
from unittest.mock import patch

import heat as ht
from heat.core import _config
from heat.core.io import _registry
from heat.testing.basic_test import TestCase


class TestRegistry(TestCase):
    """Tests for :mod:`heat.core.io._registry`."""

    def setUp(self):
        self._saved = dict(_registry._REGISTRY)
        self._saved_methods = {
            name: method for name, method in vars(ht.DNDarray).items() if name.startswith("save_")
        }

    def tearDown(self):
        _registry._REGISTRY.clear()
        _registry._REGISTRY.update(self._saved)
        for name in [name for name in vars(ht.DNDarray) if name.startswith("save_")]:
            delattr(ht.DNDarray, name)
        for name, method in self._saved_methods.items():
            setattr(ht.DNDarray, name, method)

    def test_builtin_formats_are_registered(self):
        formats = _registry.registered_formats()
        for name in ("csv", "hdf5", "netcdf", "zarr"):
            self.assertIn(name, formats)
        self.assertIn(".csv", _registry.registered_extensions())
        self.assertIn(".h5", _registry.registered_extensions())

    def test_no_extension_is_claimed_twice(self):
        seen = {}
        for spec in _registry.registered_formats().values():
            for extension in spec.extensions:
                self.assertNotIn(
                    extension,
                    seen,
                    f"{extension} claimed by both {seen.get(extension)} and {spec.name}",
                )
                seen[extension] = spec.name

    def test_register_rejects_conflicting_extension(self):
        with self.assertRaises(ValueError):
            _registry.register_format("conflicting", {".CSV"})

    def test_register_normalises_extension_case(self):
        """Extensions are stored lower-case, so lookups and conflicts ignore case."""
        loader = lambda path: None
        spec = _registry.register_format("heat_upper", [".TXT"], loader=loader)
        self.assertEqual(spec.extensions, frozenset({".txt"}))
        for path in ("data.txt", "DATA.TXT", "dir/data.txt/"):
            self.assertIs(_registry.handler_for_path(path, "load"), loader)
        with self.assertRaisesRegex(ValueError, "heat_upper"):
            _registry.register_format("heat_lower", {".txt"}, loader=lambda path: None)

    def test_register_allows_reregistering_same_format(self):
        spec = _registry.register_format("csv", {".csv"}, loader=lambda path: None)
        self.assertEqual(spec.name, "csv")

    def test_supports_rejects_broken_dependency(self):
        """A dependency with a module spec can still fail at import time."""
        dependency = "heat_broken_io_dependency"
        # the failed import is cached, which would make a repeated run see no import
        self.addCleanup(_config._import_optional.cache_clear)
        _registry.register_format(
            "heat_broken", {".HEATBROKEN"}, dependency=dependency, loader=lambda path: None
        )
        with patch.object(_config, "is_installed", return_value=True):
            with patch.object(_config.importlib, "import_module", side_effect=ImportError) as load:
                self.assertFalse(_registry.supports("heat_broken"))
                self.assertFalse(_registry.supports("heat_broken"))
                load.assert_called_once_with(dependency)
                with self.assertRaisesRegex(RuntimeError, dependency):
                    _registry.handler_for_path("data.heatbroken", "load")

    def test_supports(self):
        for name in ("csv", "hdf5", "netcdf", "zarr"):
            with self.subTest(name=name):
                self.assertIsInstance(_registry.supports(name), bool)
        # optional dependencies are addressable by import name too
        self.assertIsInstance(_registry.supports("pandas"), bool)
        with self.assertRaises(ValueError):
            _registry.supports("not_a_format_or_dependency")

    def test_available_formats(self):
        formats = ht.io.available_formats()
        self.assertEqual(set(formats), set(_registry.registered_formats()))
        for name, usable in formats.items():
            self.assertEqual(usable, ht.io.supports(name), name)

    def test_format_usability_requires_import(self):
        """Formats, dependencies and the deprecated helpers all require a working import."""
        cases = [
            ("hdf5", "h5py", ht.io.supports_hdf5),
            ("netcdf", "netCDF4", ht.io.supports_netcdf),
            ("zarr", "zarr", ht.io.supports_zarr),
            ("pandas", "pandas", ht.io.supports_pandas),
        ]
        broken = patch.object(_config, "_import_optional", return_value=(None, "ImportError"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            for name, dependency, deprecated in cases:
                with self.subTest(name=name):
                    importable = _config.optional_import(dependency) is not None
                    self.assertEqual(ht.io.supports(name), importable)
                    self.assertEqual(deprecated(), importable)
                    with broken:
                        self.assertFalse(ht.io.supports(name))
                        self.assertFalse(deprecated())

    def test_deprecated_helpers_warn(self):
        for deprecated in (
            ht.io.supports_hdf5,
            ht.io.supports_netcdf,
            ht.io.supports_zarr,
            ht.io.supports_pandas,
        ):
            with self.subTest(function=deprecated.__name__):
                with self.assertWarns(DeprecationWarning):
                    deprecated()

    def test_unknown_extension_raises_value_error(self):
        for direction in ("load", "save"):
            with self.assertRaises(ValueError):
                _registry.handler_for_path("data.unknownext", direction)
        with self.assertRaises(ValueError):
            ht.load("data.unknownext")

    def test_missing_dependency_raises_runtime_error(self):
        """Dispatch honours the declared dependency, even though the handlers exist."""
        _registry.register_format(
            "heat_fake_format",
            {".heatfake"},
            dependency="heat_no_such_module_xyz",
            loader=lambda path: None,
            saver=lambda data, path: None,
        )
        # the saver is not bound as a method while its dependency is missing
        self.assertFalse(hasattr(ht.DNDarray, "save_heat_fake_format"))
        for direction in ("load", "save"):
            with self.assertRaisesRegex(RuntimeError, "heat_no_such_module_xyz"):
                _registry.handler_for_path("data.heatfake", direction)
        with self.assertRaisesRegex(RuntimeError, "heat_no_such_module_xyz"):
            ht.save(ht.arange(3), "data.heatfake")

    def test_unsupported_direction_raises_value_error(self):
        """A format that is readable but not writable must say so."""
        _registry.register_format(
            "heat_readonly_format", {".heatreadonly"}, loader=lambda path: None
        )
        self.assertIsNotNone(_registry.handler_for_path("data.heatreadonly", "load"))
        with self.assertRaisesRegex(ValueError, "does not support saving"):
            _registry.handler_for_path("data.heatreadonly", "save")

    def test_reregistering_unbinds_save_method(self):
        """Re-registering without a usable saver removes the method the registry bound."""

        def save_tmp(data, path):
            pass

        for unusable in ({"saver": None}, {"saver": save_tmp, "dependency": "heat_no_such_module_xyz"}):
            with self.subTest(**unusable):
                _registry.register_format("heat_tmp", {".heattmp"}, saver=save_tmp)
                self.assertIs(ht.DNDarray.save_heat_tmp, save_tmp)
                _registry.register_format("heat_tmp", {".heattmp"}, **unusable)
                self.assertFalse(hasattr(ht.DNDarray, "save_heat_tmp"))

    def test_reregistering_keeps_save_method_not_bound_by_registry(self):
        def save_registered(data, path):
            pass

        def save_manual(data, path):
            pass

        _registry.register_format("heat_tmp", {".heattmp"}, saver=save_registered)
        ht.DNDarray.save_heat_tmp = save_manual
        _registry.register_format("heat_tmp", {".heattmp"}, saver=None)
        self.assertIs(ht.DNDarray.save_heat_tmp, save_manual)

    def test_reregistering_rebinds_save_method(self):
        """`DNDarray.save_<format>` follows the saver of the latest registration."""
        calls = []

        def save_csv(data, path, sep=","):
            calls.append((data, path, sep))

        spec = _registry.registered_formats()["csv"]
        _registry.register_format("csv", spec.extensions, loader=spec.loader, saver=save_csv)
        data = ht.arange(3, split=0)
        data.save_csv("data.csv", sep=";")
        ht.save(data, "data.csv")
        self.assertEqual(len(calls), 2)
        self.assertIs(calls[0][0], data)
        self.assertEqual(calls[0][1:], ("data.csv", ";"))
        self.assertEqual(calls[1][1:], ("data.csv", ","))


if __name__ == "__main__":
    unittest.main()
