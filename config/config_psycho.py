from dataclasses import dataclass
from dataclasses_json import dataclass_json


@dataclass_json
@dataclass
class ConfigPsycho:

    experiment_id: str = "bw23_001"
