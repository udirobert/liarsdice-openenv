from openenv.core import EnvClient
from openenv.core.client_types import StepResult

from .models import LiarsDiceAction, LiarsDiceObservation, LiarsDiceState


class LiarsDiceEnv(EnvClient[LiarsDiceAction, LiarsDiceObservation, LiarsDiceState]):
    def _step_payload(self, action: LiarsDiceAction) -> dict:
        return {
            "action_type": action.action_type,
            "quantity": action.quantity,
            "face": action.face,
        }

    def _parse_result(self, payload: dict) -> StepResult[LiarsDiceObservation]:
        obs_data = payload.get("observation", {})
        observation = LiarsDiceObservation(
            **obs_data,
            done=payload.get("done", obs_data.get("done", False)),
            reward=payload.get("reward", obs_data.get("reward")),
        )
        return StepResult(
            observation=observation,
            reward=payload.get("reward", obs_data.get("reward")),
            done=payload.get("done", obs_data.get("done", False)),
        )

    def _parse_state(self, payload: dict) -> LiarsDiceState:
        return LiarsDiceState(**payload)
