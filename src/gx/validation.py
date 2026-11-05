import re

from pydantic import BaseModel, ConfigDict

SHA = re.compile(r"^[0-9a-f]{40}$")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
