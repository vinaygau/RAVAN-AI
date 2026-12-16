"""Browser entry point for the Ravan AI driving simulation."""

from __future__ import annotations

import asyncio

import pygame

from src.ravan_game.agent import RuleBasedDrivingAgent
from src.ravan_game.renderer import (
    DRIVE_MODE_RECT,
    HEIGHT,
    MOUSE_ACCEL_RECT,
    MOUSE_BRAKE_RECT,
    MOUSE_LEFT_RECT,
    MOUSE_RIGHT_RECT,
    PAUSE_RECT,
    RESTART_RECT,
    WIDTH,
    GameRenderer,
)
from src.ravan_game.risk import RiskAssessment, analyze_risk
from src.ravan_game.route_rl import plan_lane_path
from src.ravan_game.simulation import DrivingSimulation


ACTION_INPUTS = {
    "coast": (0.0, 0.0, False),
    "accelerate": (1.0, 0.0, False),
    "brake": (-1.0, 0.0, False),
    "steer_left": (0.0, -1.0, False),
    "steer_right": (0.0, 1.0, False),
}


def guidance_for(risk: RiskAssessment, agent: RuleBasedDrivingAgent) -> str:
    if risk.collision:
        return "A collision was detected. The simulation has paused; press R to restart."
    if risk.risk_level in {"HIGH", "CRITICAL"} or (risk.ttc_s is not None and risk.ttc_s < 3.0):
        return "Traffic is closing quickly. Brake gently and leave more room."
    if agent.target_lane is not None:
        return "Checking the nearby gaps before completing the lane change."
    if risk.risk_level == "MODERATE":
        return "Nearby traffic is being monitored. Keep a careful following gap."
    return "The road ahead is clear. Hold a steady pace."


def start_run(seed: int) -> tuple[DrivingSimulation, RuleBasedDrivingAgent, RiskAssessment]:
    simulation = DrivingSimulation(seed=seed)
    agent = RuleBasedDrivingAgent()
    return simulation, agent, analyze_risk(simulation)


async def main() -> None:
    pygame.init()
    pygame.display.set_caption("Ravan AI Driving Assistant")
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    clock = pygame.time.Clock()
    renderer = GameRenderer()

    simulation, agent, assessment = start_run(2026)
    agent_drive = False
    paused = False
    started = True
    running = True
    seed = 2026
    status_message = "Simulation started. Use W / A / S / D or switch to Agent Drive."
    mouse_action: str | None = None
    lane_plan = plan_lane_path(simulation, assessment)
    last_plan_time = -1.0

    while running:
        dt = min(clock.tick(60) / 1000.0, 0.05)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_g:
                    agent_drive = not agent_drive
                    agent.reset()
                    mouse_action = None
                    status_message = (
                        "Agent Drive is managing the simulated car."
                        if agent_drive
                        else "Manual driving selected. You are in control."
                    )
                elif event.key == pygame.K_p:
                    if assessment.collision:
                        seed += 1
                        simulation, agent, assessment = start_run(seed)
                        paused = False
                        status_message = "New simulation started."
                    else:
                        paused = not paused
                        status_message = "Simulation paused." if paused else "Simulation resumed."
                elif event.key == pygame.K_r:
                    seed += 1
                    simulation, agent, assessment = start_run(seed)
                    paused = False
                    mouse_action = None
                    status_message = "Simulation restarted. You are in control."
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if DRIVE_MODE_RECT.collidepoint(event.pos):
                    agent_drive = not agent_drive
                    agent.reset()
                    mouse_action = None
                    status_message = "Agent Drive is managing the simulated car." if agent_drive else "Manual driving selected."
                elif PAUSE_RECT.collidepoint(event.pos):
                    if assessment.collision:
                        seed += 1
                        simulation, agent, assessment = start_run(seed)
                        paused = False
                        status_message = "New simulation started."
                    else:
                        paused = not paused
                        status_message = "Simulation paused." if paused else "Simulation resumed."
                elif RESTART_RECT.collidepoint(event.pos):
                    seed += 1
                    simulation, agent, assessment = start_run(seed)
                    paused = False
                    mouse_action = None
                    status_message = "Simulation restarted."
                elif MOUSE_ACCEL_RECT.collidepoint(event.pos):
                    mouse_action = "accelerate"
                elif MOUSE_BRAKE_RECT.collidepoint(event.pos):
                    mouse_action = "brake"
                elif MOUSE_LEFT_RECT.collidepoint(event.pos):
                    mouse_action = "steer_left"
                elif MOUSE_RIGHT_RECT.collidepoint(event.pos):
                    mouse_action = "steer_right"
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                mouse_action = None

        if not running:
            break

        if not paused:
            if agent_drive:
                action = agent.choose_action(simulation, assessment)
                throttle, steering, handbrake = ACTION_INPUTS[action]
            elif mouse_action:
                throttle, steering, handbrake = ACTION_INPUTS[mouse_action]
            else:
                keys = pygame.key.get_pressed()
                throttle = float(keys[pygame.K_w] or keys[pygame.K_UP])
                throttle -= float(keys[pygame.K_s] or keys[pygame.K_DOWN])
                steering = float(keys[pygame.K_d] or keys[pygame.K_RIGHT])
                steering -= float(keys[pygame.K_a] or keys[pygame.K_LEFT])
                handbrake = bool(keys[pygame.K_SPACE])
            simulation.update(dt, throttle=throttle, steering=steering, handbrake=handbrake)
            assessment = analyze_risk(simulation)
            if assessment.collision:
                paused = True
                status_message = "Collision detected. Press R to restart the simulation."

        if simulation.elapsed_s - last_plan_time >= 0.5:
            lane_plan = plan_lane_path(simulation, assessment)
            last_plan_time = simulation.elapsed_s

        renderer.draw(
            screen,
            simulation,
            assessment,
            paused=paused,
            started=started,
            chat_history=[
                (
                    "assistant",
                    "Traffic coach is active. Check gaps and lane safety before you move.",
                ),
            ],
            chat_input="",
            chat_focused=False,
            ai_pending=False,
            model_name="Traffic coach",
            status_message=status_message,
            voice_enabled=False,
            selected_tab="Drive",
            agent_drive=agent_drive,
            live_guidance=guidance_for(assessment, agent),
            learning_hint=(
                "Agent Drive checks front and rear gaps before changing lanes."
                if agent_drive
                else "Use the wheel and pedals below, or press W / A / S / D."
            ),
            lane_plan=lane_plan,
        )
        pygame.display.flip()
        await asyncio.sleep(0)


asyncio.run(main())
