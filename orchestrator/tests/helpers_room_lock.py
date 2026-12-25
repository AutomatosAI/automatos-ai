"""A stand-in for the Redis that every worker of one install shares, for the tests of a room's lock.

``SharedRedis`` holds the keys in a dict and answers the commands the room's lock and the turn markers use. The
lock's three scripts are answered by the same rules in Python: the Lua text itself runs only on a real Redis. No key
runs out by itself: a test that needs one gone deletes it. ``Unreachable`` is a Redis that answers nothing.
"""
from __future__ import annotations

from typing import Any, Dict, List

from redis.exceptions import ConnectionError as RedisUnreachable

from services.chat_turns import TurnRegistry
from services.rooms.room_lock import LET_GO, LOCK_KEY, RENEW, TAKE


class SharedRedis:
    def __init__(self) -> None:
        self.values: Dict[str, str] = {}
        self.renewed: List[str] = []

    async def eval(self, script: str, numkeys: int, *args: Any) -> int:
        keys, argv = args[:numkeys], args[numkeys:]
        return {TAKE: self._take, RENEW: self._renew, LET_GO: self._let_go}[script](keys, argv)

    def _take(self, keys: Any, argv: Any) -> int:
        (lock, place), token = keys, argv[0]
        holder, waiting = self.values.get(lock), self.values.get(place)
        if holder == token:
            return 1
        if waiting is not None and waiting != token:
            return 0
        if holder is not None:
            self.values[place] = token
            return 0
        self.values[lock] = token
        self.values.pop(place, None)
        return 1

    def _renew(self, keys: Any, argv: Any) -> int:
        self.renewed.append(keys[0])
        return int(self.values.get(keys[0]) == argv[0])

    def _let_go(self, keys: Any, argv: Any) -> int:
        if self.values.get(keys[0]) != argv[0]:
            return 0
        del self.values[keys[0]]
        return 1

    async def get(self, key: str) -> Any:
        return self.values.get(key)

    async def set(self, key: str, value: str, **_: Any) -> bool:
        self.values[key] = value
        return True

    async def exists(self, key: str) -> int:
        return int(key in self.values)

    async def delete(self, key: str) -> int:
        return int(self.values.pop(key, None) is not None)


class Unreachable:
    """Every command fails as redis-py's do when the server cannot be reached."""

    async def _fails(self, *_: Any, **__: Any) -> Any:
        raise RedisUnreachable("connection refused")

    eval = get = set = exists = delete = _fails


class SharedRegistry(TurnRegistry):
    """The turn registry on ``client`` (None: an install with no Redis)."""

    def __init__(self, client: Any) -> None:
        super().__init__()
        self._shared = client

    def _client(self) -> Any:
        return self._shared


def lock_of(room_id: Any) -> str:
    return LOCK_KEY.format(room_id=room_id)


__all__ = ["SharedRedis", "SharedRegistry", "Unreachable", "lock_of"]
