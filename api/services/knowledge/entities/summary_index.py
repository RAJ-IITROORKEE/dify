"""Summary-index setting shared by the pipeline schemas and the index processors."""

from typing import NotRequired, TypedDict


class SummaryIndexSettingDict(TypedDict):
    enable: bool
    model_name: NotRequired[str]
    model_provider_name: NotRequired[str]
    summary_prompt: NotRequired[str]
