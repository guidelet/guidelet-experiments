"""Generic Strategy/Factory registry used across all GX extension points."""

from collections.abc import Callable


class Registry[T]:
    """Generic registry mapping string keys to strategy values or factories."""

    def __init__(
        self,
        duplicate_error: Callable[[str], Exception] | None = None,
        unknown_error: Callable[[str], Exception] | None = None,
    ) -> None:
        self._entries: dict[str, T] = {}
        self._duplicate_error = duplicate_error or (
            lambda name: ValueError(f"Already registered: {name}")
        )
        self._unknown_error = unknown_error or (
            lambda name: ValueError(f"Unknown registered entry: {name}")
        )

    @property
    def entries(self) -> dict[str, T]:
        return self._entries

    def register(self, name: str, value: T) -> None:
        if name in self._entries:
            raise self._duplicate_error(name)
        self._entries[name] = value

    def get(self, name: str) -> T:
        try:
            return self._entries[name]
        except KeyError as error:
            raise self._unknown_error(name) from error

    def names(self) -> list[str]:
        return sorted(self._entries)

    def __contains__(self, name: object) -> bool:
        return name in self._entries
