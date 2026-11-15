from typing import NotRequired, TypedDict


class Profile(TypedDict):
    user_id: str
    ability: float
    effort: float
    initial_cross_successes: NotRequired[int]
    initial_cross_failures: NotRequired[int]
