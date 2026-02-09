"""Tests for configuration loading and environment setup."""

import os
import tempfile
from pathlib import Path

import pytest
import yaml

import sys
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from src.config.loader import load_config
from src.config.environment import setup_environment


class TestLoadConfig:
    """Tests for config file loading and validation."""

    def _write_yaml(self, tmp_path: Path, data: dict) -> str:
        path = tmp_path / "config.yaml"
        path.write_text(yaml.dump(data))
        return str(path)

    def test_load_valid_cpu_config(self, tmp_path):
        cfg_path = self._write_yaml(tmp_path, {
            "chunk_size": 256,
            "local_cpu": True,
            "max_local_cpu_size": 5.0,
        })
        config = load_config(cfg_path)
        assert config["chunk_size"] == 256
        assert config["local_cpu"] is True

    def test_load_valid_disk_config(self, tmp_path):
        cfg_path = self._write_yaml(tmp_path, {
            "chunk_size": 256,
            "local_cpu": False,
            "max_local_cpu_size": 5.0,
            "local_disk": "file://local_disk/",
            "max_local_disk_size": 10.0,
        })
        config = load_config(cfg_path)
        assert config["local_disk"] == "file://local_disk/"

    def test_invalid_chunk_size(self, tmp_path):
        cfg_path = self._write_yaml(tmp_path, {
            "chunk_size": 300,  # not a power of 2
            "local_cpu": True,
            "max_local_cpu_size": 5.0,
        })
        with pytest.raises(ValueError, match="power of 2"):
            load_config(cfg_path)

    def test_invalid_disk_path(self, tmp_path):
        cfg_path = self._write_yaml(tmp_path, {
            "chunk_size": 256,
            "local_cpu": False,
            "max_local_cpu_size": 5.0,
            "local_disk": "/bad/path",
        })
        with pytest.raises(ValueError, match="file://"):
            load_config(cfg_path)

    def test_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/config.yaml")


class TestSetupEnvironment:
    """Tests for environment variable setup."""

    def test_default_cpu_offload(self):
        config = setup_environment()
        assert os.environ.get("LMCACHE_CHUNK_SIZE") == "256"
        assert os.environ.get("LMCACHE_LOCAL_CPU") == "True"
        assert config["chunk_size"] == 256

    def test_from_dict(self):
        config = setup_environment(config={
            "chunk_size": 512,
            "local_cpu": False,
            "max_local_cpu_size": 10,
            "local_disk": "file:///tmp/cache/",
            "max_local_disk_size": 20,
        })
        assert os.environ.get("LMCACHE_CHUNK_SIZE") == "512"
        assert os.environ.get("LMCACHE_LOCAL_CPU") == "False"
        assert os.environ.get("LMCACHE_LOCAL_DISK") == "file:///tmp/cache/"

    def test_from_yaml_file(self, tmp_path):
        cfg_path = tmp_path / "test.yaml"
        cfg_path.write_text(yaml.dump({
            "chunk_size": 128,
            "local_cpu": True,
            "max_local_cpu_size": 3,
        }))
        config = setup_environment(config_file=str(cfg_path))
        assert os.environ.get("LMCACHE_CHUNK_SIZE") == "128"
        assert os.environ.get("LMCACHE_CONFIG_FILE") == str(cfg_path.resolve())
