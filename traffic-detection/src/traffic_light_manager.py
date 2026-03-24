"""
=====================================================
 TrafficAI — Smart Traffic Light Manager
 AI-Powered Traffic Signal Control
=====================================================
 Detects vehicle density and automatically controls
 traffic light colors (RED/YELLOW/GREEN)
 
 Usage:
   manager = TrafficLightManager()
   manager.analyze_traffic(vehicle_count, vehicle_types)
   manager.get_light_state()
=====================================================
"""

import logging
from enum import Enum
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import time

logger = logging.getLogger("TrafficAI.TrafficLight")


class LightState(Enum):
    """Traffic light states"""
    RED = "RED"
    YELLOW = "YELLOW"
    GREEN = "GREEN"


class TrafficLightManager:
    """
    Intelligent traffic light system that:
    - Detects vehicle density from AI detections
    - Calculates congestion levels
    - Automatically switches light colors
    - Adapts timing based on traffic flow
    """

    def __init__(self, 
                 min_green_time: int = 10,      # Min seconds light stays green
                 max_green_time: int = 60,      # Max seconds light stays green
                 yellow_time: int = 3,           # Yellow light duration
                 min_red_time: int = 5):         # Min seconds light stays red
        """
        Initialize traffic light manager.
        
        Args:
            min_green_time: Minimum green light duration (seconds)
            max_green_time: Maximum green light duration (seconds)
            yellow_time: Yellow light duration (seconds)
            min_red_time: Minimum red light duration (seconds)
        """
        self.min_green_time = min_green_time
        self.max_green_time = max_green_time
        self.yellow_time = yellow_time
        self.min_red_time = min_red_time
        
        # State tracking
        self._current_state = LightState.RED
        self._state_start_time = datetime.now()
        self._state_duration = 0
        
        # Traffic analysis
        self._vehicle_count = 0
        self._traffic_density = 0.0  # 0.0 to 1.0
        self._waiting_vehicles = 0
        self._vehicle_types_count = {}
        self._last_detection_time = None
        
        # History
        self._state_changes = []
        self._traffic_history = []
        
        logger.info("✓ Traffic Light Manager initialized")
        logger.info(f"  Green: {min_green_time}-{max_green_time}s")
        logger.info(f"  Yellow: {yellow_time}s | Red min: {min_red_time}s")

    def analyze_traffic(self, detections: List[Dict], image_size: tuple) -> Dict:
        """
        Analyze incoming detections to calculate traffic metrics.
        
        Args:
            detections: List of detection dicts with class_name, bbox, confidence
            image_size: Tuple of (width, height)
            
        Returns:
            Dict with traffic analysis results
        """
        self._last_detection_time = datetime.now()
        
        # Count vehicles by type
        self._vehicle_types_count = {}
        vehicle_classes = ["car", "truck", "bus", "motorcycle", "bicycle"]
        
        for det in detections:
            class_name = det.get("class_name", "unknown")
            if class_name in vehicle_classes:
                self._vehicle_types_count[class_name] = \
                    self._vehicle_types_count.get(class_name, 0) + 1
        
        # Total vehicle count
        self._vehicle_count = sum(self._vehicle_types_count.values())
        
        # Calculate traffic density (0.0 to 1.0)
        # More vehicles = higher density
        max_vehicles_per_lane = 15  # Threshold for full congestion
        self._traffic_density = min(
            self._vehicle_count / max_vehicles_per_lane, 
            1.0
        )
        
        # Estimate waiting vehicles (vehicles in center area of image)
        self._waiting_vehicles = self._count_waiting_vehicles(
            detections, image_size
        )
        
        result = {
            "timestamp": datetime.now().isoformat(),
            "total_vehicles": self._vehicle_count,
            "traffic_density": round(self._traffic_density, 2),
            "waiting_vehicles": self._waiting_vehicles,
            "vehicle_types": self._vehicle_types_count,
            "congestion_level": self._get_congestion_level(),
            "recommended_action": self._get_recommended_action(),
        }
        
        # Store in history
        self._traffic_history.append(result)
        if len(self._traffic_history) > 100:
            self._traffic_history = self._traffic_history[-100:]
        
        logger.debug(f"Traffic analysis: {self._traffic_density:.2%} density, "
                    f"{self._vehicle_count} vehicles")
        
        return result

    def _count_waiting_vehicles(self, detections: List[Dict], 
                                image_size: tuple) -> int:
        """
        Count vehicles in the center/stopping zone of the intersection.
        Vehicles in the middle of the image are considered "waiting".
        """
        width, height = image_size
        center_zone = {
            "x_min": width * 0.3,
            "x_max": width * 0.7,
            "y_min": height * 0.3,
            "y_max": height * 0.7,
        }
        
        waiting = 0
        for det in detections:
            bbox = det.get("bbox", {})
            cx = bbox.get("cx", 0)
            cy = bbox.get("cy", 0)
            
            if (center_zone["x_min"] <= cx <= center_zone["x_max"] and
                center_zone["y_min"] <= cy <= center_zone["y_max"]):
                waiting += 1
        
        return waiting

    def _get_congestion_level(self) -> str:
        """Classify traffic congestion level"""
        if self._traffic_density < 0.33:
            return "LOW"
        elif self._traffic_density < 0.66:
            return "MEDIUM"
        else:
            return "HIGH"

    def _get_recommended_action(self) -> str:
        """Get recommended light action based on traffic"""
        congestion = self._get_congestion_level()
        
        if congestion == "LOW":
            return "TURN_GREEN_SHORT"  # Quick green for light traffic
        elif congestion == "MEDIUM":
            return "TURN_GREEN_NORMAL"  # Normal green
        else:
            return "EXTEND_GREEN"  # Extend green for heavy traffic

    def update_light_state(self) -> Dict:
        """
        Update traffic light state based on elapsed time and traffic.
        Automatically transitions: GREEN → YELLOW → RED → GREEN
        
        Returns:
            Dict with current light state and timing info
        """
        elapsed = (datetime.now() - self._state_start_time).total_seconds()
        
        # State machine
        should_change = False
        
        if self._current_state == LightState.GREEN:
            # Calculate green time based on traffic density
            adaptive_green_time = self._calculate_adaptive_green_time()
            
            if elapsed >= adaptive_green_time:
                self._transition_to(LightState.YELLOW)
                should_change = True
        
        elif self._current_state == LightState.YELLOW:
            if elapsed >= self.yellow_time:
                self._transition_to(LightState.RED)
                should_change = True
        
        elif self._current_state == LightState.RED:
            if elapsed >= self.min_red_time:
                self._transition_to(LightState.GREEN)
                should_change = True
        
        remaining_time = self._calculate_remaining_time()
        
        if should_change:
            logger.info(f"🚦 Light changed to {self._current_state.value}")
        
        return {
            "current_state": self._current_state.value,
            "state_start_time": self._state_start_time.isoformat(),
            "elapsed_seconds": round(elapsed, 1),
            "remaining_seconds": round(remaining_time, 1),
            "traffic_density": round(self._traffic_density, 2),
            "vehicle_count": self._vehicle_count,
            "last_change": self._state_changes[-1] if self._state_changes else None,
        }

    def _calculate_adaptive_green_time(self) -> int:
        """
        Calculate green light duration based on traffic density.
        More traffic = longer green time.
        """
        if self._traffic_density < 0.33:
            # Light traffic: short green
            return self.min_green_time
        elif self._traffic_density < 0.66:
            # Medium traffic: normal green
            mid_time = (self.min_green_time + self.max_green_time) / 2
            return int(mid_time)
        else:
            # Heavy traffic: extended green
            return self.max_green_time

    def _calculate_remaining_time(self) -> float:
        """Calculate remaining time in current state"""
        elapsed = (datetime.now() - self._state_start_time).total_seconds()
        
        if self._current_state == LightState.GREEN:
            total_time = self._calculate_adaptive_green_time()
        elif self._current_state == LightState.YELLOW:
            total_time = self.yellow_time
        else:  # RED
            total_time = self.min_red_time
        
        remaining = max(0, total_time - elapsed)
        return remaining

    def _transition_to(self, new_state: LightState):
        """Transition to a new light state"""
        self._current_state = new_state
        self._state_start_time = datetime.now()
        
        self._state_changes.append({
            "timestamp": self._state_start_time.isoformat(),
            "state": new_state.value,
            "traffic_density": round(self._traffic_density, 2),
            "vehicle_count": self._vehicle_count,
        })
        
        # Keep history limited
        if len(self._state_changes) > 200:
            self._state_changes = self._state_changes[-200:]

    def get_light_state(self) -> LightState:
        """Get current light state"""
        return self._current_state

    def get_status(self) -> Dict:
        """Get complete traffic light and traffic status"""
        self.update_light_state()
        
        return {
            "light": {
                "state": self._current_state.value,
                "remaining_seconds": round(
                    self._calculate_remaining_time(), 1
                ),
                "elapsed_seconds": round(
                    (datetime.now() - self._state_start_time).total_seconds(), 1
                ),
            },
            "traffic": {
                "total_vehicles": self._vehicle_count,
                "waiting_vehicles": self._waiting_vehicles,
                "density": round(self._traffic_density, 2),
                "congestion": self._get_congestion_level(),
                "vehicle_types": self._vehicle_types_count,
                "last_detection": self._last_detection_time.isoformat() 
                                if self._last_detection_time else None,
            },
            "recommendations": {
                "action": self._get_recommended_action(),
                "description": self._get_action_description(),
            },
            "history": {
                "state_changes": self._state_changes[-10:],  # Last 10 changes
                "traffic_samples": self._traffic_history[-10:],  # Last 10 samples
            },
        }

    def _get_action_description(self) -> str:
        """Get human-readable description of current action"""
        action = self._get_recommended_action()
        congestion = self._get_congestion_level()
        
        descriptions = {
            "TURN_GREEN_SHORT": f"Light traffic ({congestion}) - Green light: short duration (10s)",
            "TURN_GREEN_NORMAL": f"Moderate traffic ({congestion}) - Green light: normal duration (30s)",
            "EXTEND_GREEN": f"Heavy traffic ({congestion}) - Green light: extended duration (60s)",
        }
        
        return descriptions.get(action, "Monitoring traffic...")

    def force_light_state(self, state: str) -> Dict:
        """
        Manually override and force a specific light state.
        Useful for emergency vehicles or special conditions.
        """
        try:
            new_state = LightState[state.upper()]
            self._transition_to(new_state)
            logger.warning(f"🚨 Light manually forced to {state}")
            return {"success": True, "state": new_state.value}
        except KeyError:
            logger.error(f"Invalid state: {state}")
            return {
                "success": False, 
                "error": f"Invalid state. Use: RED, YELLOW, GREEN"
            }

    def reset(self):
        """Reset traffic light manager to initial state"""
        self._current_state = LightState.RED
        self._state_start_time = datetime.now()
        self._vehicle_count = 0
        self._traffic_density = 0.0
        self._waiting_vehicles = 0
        self._vehicle_types_count = {}
        logger.info("🔄 Traffic Light Manager reset")
