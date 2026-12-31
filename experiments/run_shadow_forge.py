#!/usr/bin/env python3
"""
Launch the Shadow-Build Dual-Forge experiment:
  BEFORE (Raw Local Qwen3.5-4B)
  -> Shadow-Build vs. MIT deepseek/deepseek-v4.1-flash-1214 (<think> + <tool_call> + code)
  -> Isolated ORPO Contrastive Training into `game_craft_deepseek.lobe` (0% forgetting)
  -> AFTER (Pure Weights on Flappy Bird + UNSEEN Neon Asteroid Dodger)
  -> Generates playable side-by-side `arena.html`!
"""
from living_mind.brain import LivingBrain
from living_mind.shadow_forge import ShadowBuildForge
from living_mind.vault import ExactVault


def main() -> None:
    vault = ExactVault()
    brain = LivingBrain()
    forge = ShadowBuildForge(vault, brain)
    summary = forge.run_flappy_forge_experiment()
    print("\nOpen the playable Before vs. After vs. Teacher Arena:")
    print(f"  {summary['arena_html']}")


if __name__ == "__main__":
    main()
