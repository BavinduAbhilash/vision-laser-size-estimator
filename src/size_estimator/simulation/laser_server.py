from __future__ import annotations

import logging
import socket
import threading
import time
from contextlib import suppress
from dataclasses import dataclass

import numpy as np

from size_estimator.config import SimulatedLaserConfig
from size_estimator.simulation.models import LaserSimulatorStats
from size_estimator.simulation.world import SimulationWorld

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class _MutableStats:
    client_connections: int = 0
    active_clients: int = 0
    generated_samples: int = 0
    valid_samples: int = 0
    malformed_samples: int = 0
    dropped_samples: int = 0
    outlier_samples: int = 0
    forced_disconnects: int = 0
    bytes_sent: int = 0


class LaserSerialSimulator:
    """TCP endpoint compatible with PySerial's socket:// transport."""

    def __init__(
        self,
        world: SimulationWorld,
        config: SimulatedLaserConfig,
        seed: int,
    ) -> None:
        self._world = world
        self._config = config
        self._seed = seed
        self._listener: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self._client_threads: set[threading.Thread] = set()
        self._client_sockets: set[socket.socket] = set()
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._stats = _MutableStats()
        self._bound_port: int | None = None

    @property
    def serial_url(self) -> str:
        if self._bound_port is None:
            raise RuntimeError("Laser simulator has not been started")
        host = "127.0.0.1" if self._config.host in {"0.0.0.0", "::"} else self._config.host
        return f"socket://{host}:{self._bound_port}"

    @property
    def is_running(self) -> bool:
        return self._listener is not None and not self._stop_event.is_set()

    def start(self) -> None:
        if self.is_running:
            raise RuntimeError("Laser simulator is already running")
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((self._config.host, self._config.port))
            listener.listen(4)
            listener.settimeout(0.2)
        except OSError:
            listener.close()
            raise
        self._listener = listener
        self._bound_port = int(listener.getsockname()[1])
        self._stop_event.clear()
        with self._lock:
            self._stats = _MutableStats()
            self._client_sockets.clear()
            self._client_threads.clear()
        self._accept_thread = threading.Thread(
            target=self._accept_clients,
            name="laser-simulator-accept",
            daemon=True,
        )
        self._accept_thread.start()
        LOGGER.info("Laser simulator listening at %s", self.serial_url)

    def stop(self) -> None:
        self._stop_event.set()
        listener = self._listener
        self._listener = None
        if listener is not None:
            listener.close()
        with self._lock:
            clients = tuple(self._client_sockets)
        for client in clients:
            with suppress(OSError):
                client.shutdown(socket.SHUT_RDWR)
            client.close()
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=2.0)
            self._accept_thread = None
        with self._lock:
            client_threads = tuple(self._client_threads)
        for thread in client_threads:
            thread.join(timeout=2.0)

    def stats(self) -> LaserSimulatorStats:
        with self._lock:
            stats = self._stats
            return LaserSimulatorStats(
                client_connections=stats.client_connections,
                active_clients=stats.active_clients,
                generated_samples=stats.generated_samples,
                valid_samples=stats.valid_samples,
                malformed_samples=stats.malformed_samples,
                dropped_samples=stats.dropped_samples,
                outlier_samples=stats.outlier_samples,
                forced_disconnects=stats.forced_disconnects,
                bytes_sent=stats.bytes_sent,
            )

    def __enter__(self) -> LaserSerialSimulator:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.stop()

    def _accept_clients(self) -> None:
        while not self._stop_event.is_set():
            listener = self._listener
            if listener is None:
                break
            try:
                client, _ = listener.accept()
            except TimeoutError:
                continue
            except OSError as error:
                if self._stop_event.is_set():
                    break
                LOGGER.error("Laser simulator accept loop failed: %s", error)
                self._stop_event.set()
                break
            client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with self._lock:
                self._stats.client_connections += 1
                self._stats.active_clients += 1
                connection_number = self._stats.client_connections
                self._client_sockets.add(client)
            thread = threading.Thread(
                target=self._serve_client,
                args=(client, connection_number),
                name=f"laser-simulator-client-{connection_number}",
                daemon=True,
            )
            with self._lock:
                self._client_threads.add(thread)
            thread.start()

    def _serve_client(self, client: socket.socket, connection_number: int) -> None:
        rng = np.random.default_rng(self._seed + connection_number)
        sample_period = 1.0 / self._config.sample_rate_hz
        next_sample_at = time.monotonic()
        sample_index = 0
        try:
            while not self._stop_event.is_set():
                wait_seconds = max(0.0, next_sample_at - time.monotonic())
                if self._stop_event.wait(wait_seconds):
                    break
                sample_index += 1
                self._emit_sample(client, rng, sample_index)
                if (
                    self._config.disconnect_after_samples
                    and sample_index >= self._config.disconnect_after_samples
                ):
                    with self._lock:
                        self._stats.forced_disconnects += 1
                    break
                next_sample_at += sample_period
                if next_sample_at < time.monotonic() - sample_period:
                    next_sample_at = time.monotonic() + sample_period
        except OSError:
            LOGGER.debug("Laser simulator client disconnected")
        finally:
            with self._lock:
                self._stats.active_clients -= 1
                self._client_sockets.discard(client)
                self._client_threads.discard(threading.current_thread())
            client.close()

    def _emit_sample(
        self,
        client: socket.socket,
        rng: np.random.Generator,
        sample_index: int,
    ) -> None:
        config = self._config
        with self._lock:
            self._stats.generated_samples += 1

        if config.dropout_every_n_samples and sample_index % config.dropout_every_n_samples == 0:
            with self._lock:
                self._stats.dropped_samples += 1
            return

        if (
            config.malformed_every_n_samples
            and sample_index % config.malformed_every_n_samples == 0
        ):
            payload = b"DIST_MM:ERROR\r\n"
            with self._lock:
                self._stats.malformed_samples += 1
        else:
            value = (
                self._world.distance_mm()
                + config.bias_mm
                + float(rng.normal(0.0, config.gaussian_noise_std_mm))
            )
            if (
                config.outlier_every_n_samples
                and sample_index % config.outlier_every_n_samples == 0
            ):
                value += config.outlier_amount_mm
                with self._lock:
                    self._stats.outlier_samples += 1
            payload = f"DIST_MM:{value:.3f}\r\n".encode("ascii")
            with self._lock:
                self._stats.valid_samples += 1

        client.sendall(payload)
        with self._lock:
            self._stats.bytes_sent += len(payload)
