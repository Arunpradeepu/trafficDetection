import cv2
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from datetime import datetime, timedelta
import json
import os
from collections import defaultdict, deque
import threading
import queue
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple
import math
import time
video

@dataclass
class ChassisState:
    """Represents the state of a chassis in the system"""
    id: str
    current_stage: Optional[int]
    last_seen_time: datetime
    entry_time: Optional[datetime]
    visual_features: Dict
    confidence: float
    status: str  # 'active', 'removed', 'completed', 'stuck'
    stage_history: List[Dict]
    last_position: Tuple[int, int]
    movement_direction: str
    expected_transformations: List[str]
    trajectory: List[Tuple[int, int]]  # Track movement path
    velocity: float
    bbox_history: List[Tuple[int, int, int, int]]

class ChassisDetector:
    """Enhanced chassis detection using multiple computer vision techniques"""
    
    def __init__(self):
        self.background_subtractor = cv2.createBackgroundSubtractorMOG2(
            detectShadows=True, varThreshold=50)       
        self.detection_threshold = 800  # Minimum area for detection
        self.chassis_id_counter = 1
        
        # Initialize HOG descriptor for better object detection
        self.hog = cv2.HOGDescriptor()
        
        # Kalman filters for tracking
        self.kalman_filters = {}
        
        # Detection parameters
        self.min_area = 800
        self.max_area = 50000
        self.min_aspect_ratio = 1.2
        self.max_aspect_ratio = 4.0
        
    def detect_chassis(self, frame, timestamp, stage_info=None):
        """Enhanced chassis detection with multiple techniques"""
        detections = []
        
        # Method 1: Background Subtraction
        detections.extend(self._background_subtraction_detection(frame, timestamp))
        
        # Method 2: Edge-based detection for better shape recognition
        detections.extend(self._edge_based_detection(frame, timestamp))
        
        # Method 3: Contour-based detection with shape filtering
        detections.extend(self._contour_based_detection(frame, timestamp))
        
        # Remove duplicates and merge nearby detections
        detections = self._merge_nearby_detections(detections)
        
        # Filter detections based on automobile characteristics
        detections = self._filter_automobile_detections(detections, frame)
        
        return detections, self._create_debug_mask(frame, detections)
    
    def _background_subtraction_detection(self, frame, timestamp):
        """Primary detection method using background subtraction"""
        detections = []
        
        # Apply background subtraction
        fg_mask = self.background_subtractor.apply(frame)
        
        # Improved noise reduction
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            if self.min_area < area < self.max_area:
                # Get bounding box
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h
                
                # Filter based on automobile shape characteristics
                if self.min_aspect_ratio < aspect_ratio < self.max_aspect_ratio:
                    # Calculate visual features
                    roi = frame[max(0, y):min(frame.shape[0], y+h), 
                              max(0, x):min(frame.shape[1], x+w)]
                    visual_features = self._extract_visual_features(roi)
                    
                    detection = {
                        'bbox': (x, y, w, h),
                        'center': (x + w//2, y + h//2),
                        'area': area,
                        'aspect_ratio': aspect_ratio,
                        'visual_features': visual_features,
                        'timestamp': timestamp,
                        'detection_method': 'background_subtraction',
                        'confidence': min(1.0, area / 2000)  # Confidence based on size
                    }
                    detections.append(detection)
        
        return detections
    
    def _edge_based_detection(self, frame, timestamp):
        """Edge-based detection for automobiles"""
        detections = []
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Edge detection
        edges = cv2.Canny(blurred, 50, 150)
        
        # Dilate edges to connect broken lines
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dilated = cv2.dilate(edges, kernel, iterations=2)
        
        # Find contours on edges
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            if self.min_area < area < self.max_area:
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h
                
                if self.min_aspect_ratio < aspect_ratio < self.max_aspect_ratio:
                    roi = frame[max(0, y):min(frame.shape[0], y+h), 
                              max(0, x):min(frame.shape[1], x+w)]
                    visual_features = self._extract_visual_features(roi)
                    
                    detection = {
                        'bbox': (x, y, w, h),
                        'center': (x + w//2, y + h//2),
                        'area': area,
                        'aspect_ratio': aspect_ratio,
                        'visual_features': visual_features,
                        'timestamp': timestamp,
                        'detection_method': 'edge_based',
                        'confidence': 0.7  # Lower confidence for edge-based
                    }
                    detections.append(detection)
        
        return detections
    
    def _contour_based_detection(self, frame, timestamp):
        """Contour-based detection with shape analysis"""
        detections = []
        
        # Convert to HSV for better color segmentation
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Create mask for automobile-like colors (darker regions)
        lower_dark = np.array([0, 0, 0])
        upper_dark = np.array([180, 255, 100])
        dark_mask = cv2.inRange(hsv, lower_dark, upper_dark)
        
        # Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            if self.min_area < area < self.max_area:
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h
                
                # Additional shape analysis
                hull = cv2.convexHull(contour)
                hull_area = cv2.contourArea(hull)
                solidity = area / hull_area if hull_area > 0 else 0
                
                if (self.min_aspect_ratio < aspect_ratio < self.max_aspect_ratio and 
                    solidity > 0.3):  # Automobiles should have reasonable solidity
                    
                    roi = frame[max(0, y):min(frame.shape[0], y+h), 
                              max(0, x):min(frame.shape[1], x+w)]
                    visual_features = self._extract_visual_features(roi)
                    
                    detection = {
                        'bbox': (x, y, w, h),
                        'center': (x + w//2, y + h//2),
                        'area': area,
                        'aspect_ratio': aspect_ratio,
                        'visual_features': visual_features,
                        'timestamp': timestamp,
                        'detection_method': 'contour_based',
                        'confidence': 0.8,
                        'solidity': solidity
                    }
                    detections.append(detection)
        
        return detections
    
    def _merge_nearby_detections(self, detections, distance_threshold=50):
        """Merge nearby detections to avoid duplicates"""
        if len(detections) <= 1:
            return detections
        
        merged = []
        used = set()
        
        for i, det1 in enumerate(detections):
            if i in used:
                continue
                
            # Find nearby detections
            nearby = [det1]
            for j, det2 in enumerate(detections):
                if i != j and j not in used:
                    dist = self._calculate_distance(det1['center'], det2['center'])
                    if dist < distance_threshold:
                        nearby.append(det2)
                        used.add(j)
            
            # Merge nearby detections
            if len(nearby) > 1:
                merged_detection = self._merge_detections(nearby)
                merged.append(merged_detection)
            else:
                merged.append(det1)
            
            used.add(i)
        
        return merged
    
    def _merge_detections(self, detections):
        """Merge multiple detections into one"""
        # Use the detection with highest confidence as base
        base_detection = max(detections, key=lambda x: x.get('confidence', 0))
        
        # Average the positions
        centers = [det['center'] for det in detections]
        avg_center = (
            sum(c[0] for c in centers) // len(centers),
            sum(c[1] for c in centers) // len(centers)
        )
        
        # Use largest bounding box
        bboxes = [det['bbox'] for det in detections]
        min_x = min(bbox[0] for bbox in bboxes)
        min_y = min(bbox[1] for bbox in bboxes)
        max_x = max(bbox[0] + bbox[2] for bbox in bboxes)
        max_y = max(bbox[1] + bbox[3] for bbox in bboxes)
        
        merged_bbox = (min_x, min_y, max_x - min_x, max_y - min_y)
        
        base_detection.update({
            'center': avg_center,
            'bbox': merged_bbox,
            'confidence': min(1.0, base_detection.get('confidence', 0) + 0.2)
        })
        
        return base_detection
    
    def _filter_automobile_detections(self, detections, frame):
        """Filter detections to keep only automobile-like objects"""
        filtered = []
        
        for detection in detections:
            x, y, w, h = detection['bbox']
            
            # Size filtering - automobiles should be reasonably sized
            if w < 40 or h < 20 or w > 300 or h > 200:
                continue
            
            # Aspect ratio filtering - cars are typically wider than tall
            if detection['aspect_ratio'] < 1.2 or detection['aspect_ratio'] > 4.0:
                continue
            
            # Position filtering - cars should be in lower part of frame typically
            frame_height = frame.shape[0]
            if y < frame_height * 0.3:  # Skip objects in upper 30% of frame
                continue
            
            filtered.append(detection)
        
        return filtered
    
    def _extract_visual_features(self, roi):
        """Extract comprehensive visual features from region of interest"""
        if roi.size == 0 or roi.shape[0] < 5 or roi.shape[1] < 5:
            return {}
        
        try:
            # Color histogram in multiple color spaces
            hist_b = cv2.calcHist([roi], [0], None, [16], [0, 256])
            hist_g = cv2.calcHist([roi], [1], None, [16], [0, 256])
            hist_r = cv2.calcHist([roi], [2], None, [16], [0, 256])
            
            # Convert to HSV for additional features
            hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            hist_h = cv2.calcHist([hsv_roi], [0], None, [16], [0, 180])
            hist_s = cv2.calcHist([hsv_roi], [1], None, [16], [0, 256])
            hist_v = cv2.calcHist([hsv_roi], [2], None, [16], [0, 256])
            
            # Shape features
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            
            # Texture features
            mean_intensity = np.mean(gray)
            std_intensity = np.std(gray)
            
            return {
                'color_hist_b': hist_b.flatten().tolist()[:8],
                'color_hist_g': hist_g.flatten().tolist()[:8],
                'color_hist_r': hist_r.flatten().tolist()[:8],
                'color_hist_h': hist_h.flatten().tolist()[:8],
                'color_hist_s': hist_s.flatten().tolist()[:8],
                'color_hist_v': hist_v.flatten().tolist()[:8],
                'edge_density': np.sum(edges > 0) / edges.size,
                'mean_intensity': float(mean_intensity),
                'std_intensity': float(std_intensity),
                'dominant_color': tuple(map(int, np.mean(roi.reshape(-1, 3), axis=0)))
            }
        except Exception as e:
            return {'error': str(e)}
    
    def _calculate_distance(self, pos1, pos2):
        """Calculate Euclidean distance between two positions"""
        return math.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)
    
    def _create_debug_mask(self, frame, detections):
        """Create a debug visualization mask"""
        debug_frame = frame.copy()
        
        for i, detection in enumerate(detections):
            x, y, w, h = detection['bbox']
            cv2.rectangle(debug_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.circle(debug_frame, detection['center'], 5, (0, 0, 255), -1)
            
            # Add detection info
            info_text = f"ID:{i} C:{detection.get('confidence', 0):.2f}"
            cv2.putText(debug_frame, info_text, (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return debug_frame

class StageTransitionRules:
    """Enhanced rules for stage transitions and expected transformations"""
    
    def __init__(self):
        self.transition_rules = {
            (1, 2): {
                'process': 'initial_movement',
                'expected_time_range': (10, 120),
                'visual_change': 'minimal',
                'transformation': []
            },
            (2, 3): {
                'process': 'processing_stage',
                'expected_time_range': (30, 180),
                'visual_change': 'minor',
                'transformation': ['component_addition']
            },
            (3, 4): {
                'process': 'final_assembly',
                'expected_time_range': (60, 300),
                'visual_change': 'major',
                'transformation': ['body_attachment']
            }
        }
        
        # Velocity expectations (pixels per second)
        self.expected_velocity = {
            1: (5, 50),   # Slow initial movement
            2: (10, 100), # Medium speed processing
            3: (5, 80),   # Variable final assembly
            4: (20, 150)  # Fast exit
        }
    
    def get_transition_rule(self, from_stage, to_stage):
        """Get transition rule for stage movement"""
        return self.transition_rules.get((from_stage, to_stage), {
            'process': 'unknown',
            'expected_time_range': (30, 300),
            'visual_change': 'unknown',
            'transformation': []
        })
    
    def is_valid_transition(self, from_stage, to_stage, time_elapsed):
        """Check if transition is valid based on rules"""
        rule = self.get_transition_rule(from_stage, to_stage)
        min_time, max_time = rule['expected_time_range']
        return min_time <= time_elapsed <= max_time
    
    def is_valid_velocity(self, stage, velocity):
        """Check if velocity is appropriate for stage"""
        if stage in self.expected_velocity:
            min_vel, max_vel = self.expected_velocity[stage]
            return min_vel <= velocity <= max_vel
        return True

class ChassisTracker:
    """Enhanced chassis tracking system with improved algorithms"""
    
    def __init__(self):
        self.chassis_registry = {}
        self.stage_registry = defaultdict(list)
        self.stage_rules = StageTransitionRules()
        self.daily_counts = defaultdict(int)
        self.removed_chassis = set()
        self.anomalies = []
        
        # Enhanced configuration
        self.max_tracking_distance = 150
        self.visual_similarity_threshold = 0.6
        self.missing_timeout = 180  # 3 minutes
        self.velocity_smoothing = 5  # frames for velocity calculation
        
        # Tracking state
        self.last_detection_time = {}
        self.id_counter = 1
    
    def process_detections(self, detections, stage, timestamp, frame_info=None):
        """Enhanced detection processing with improved matching"""
        matched_detections = []
        unmatched_detections = detections.copy()
        
        # First pass: match with existing chassis
        for detection in detections.copy():
            best_match = self._find_best_match(detection, stage, timestamp)
            
            if best_match:
                self._update_chassis_state(best_match, detection, stage, timestamp)
                matched_detections.append((detection, best_match))
                unmatched_detections.remove(detection)
        
        # Second pass: create new chassis for unmatched detections
        for detection in unmatched_detections:
            new_chassis_id = f"AUTO{self.id_counter:03d}"
            self.id_counter += 1
            self._create_new_chassis(new_chassis_id, detection, stage, timestamp)
            matched_detections.append((detection, new_chassis_id))
        
        # Maintenance tasks
        self._check_missing_chassis(timestamp)
        self._update_velocities(timestamp)
        self._detect_anomalies(timestamp)
        
        return matched_detections
    
    def _find_best_match(self, detection, stage, timestamp):
        """Enhanced matching algorithm with multiple criteria"""
        candidates = []
        
        for chassis_id, chassis_state in self.chassis_registry.items():
            if chassis_state.status != 'active':
                continue
            
            # Check temporal feasibility
            if not self._is_temporally_feasible(chassis_state, stage, timestamp):
                continue
            
            # Calculate multi-criteria confidence
            confidence = self._calculate_enhanced_match_confidence(
                chassis_state, detection, stage, timestamp)
            
            if confidence > 0.3:  # Lower threshold for better tracking
                candidates.append((chassis_id, confidence))
        
        # Return best match
        if candidates:
            candidates.sort(key=lambda x: x[1], reverse=True)
            return candidates[0][0]
        
        return None
    
    def _is_temporally_feasible(self, chassis_state, target_stage, timestamp):
        """Check if chassis could be at target stage given time constraints"""
        if not chassis_state.current_stage:
            return target_stage == 1
        
        time_elapsed = (timestamp - chassis_state.last_seen_time).total_seconds()
        
        # Allow same stage or reasonable progression
        if target_stage == chassis_state.current_stage:
            return time_elapsed < self.missing_timeout
        elif target_stage == chassis_state.current_stage + 1:
            rule = self.stage_rules.get_transition_rule(
                chassis_state.current_stage, target_stage)
            min_time, _ = rule['expected_time_range']
            return time_elapsed >= min_time * 0.5  # 50% of minimum time
        elif target_stage > chassis_state.current_stage + 1:
            return False  # Can't skip stages
        else:
            return False  # Can't go backwards
    
    def _calculate_enhanced_match_confidence(self, chassis_state, detection, stage, timestamp):
        """Enhanced confidence calculation with multiple factors"""
        confidence = 0.0
        weights = {
            'spatial': 0.35,
            'temporal': 0.25,
            'visual': 0.20,
            'movement': 0.15,
            'velocity': 0.05
        }
        
        # Spatial continuity
        if chassis_state.last_position:
            distance = self._calculate_distance(
                chassis_state.last_position, detection['center'])
            spatial_score = max(0, 1 - distance / self.max_tracking_distance)
            confidence += spatial_score * weights['spatial']
        else:
            confidence += weights['spatial']
        
        # Temporal continuity
        time_elapsed = (timestamp - chassis_state.last_seen_time).total_seconds()
        temporal_score = self._calculate_temporal_score(
            chassis_state, stage, time_elapsed)
        confidence += temporal_score * weights['temporal']
        
        # Visual similarity
        visual_score = self._calculate_visual_similarity(
            chassis_state.visual_features, detection['visual_features'])
        confidence += visual_score * weights['visual']
        
        # Movement consistency
        movement_score = self._calculate_movement_consistency(
            chassis_state, detection['center'])
        confidence += movement_score * weights['movement']
        
        # Velocity consistency
        velocity_score = self._calculate_velocity_consistency(
            chassis_state, detection, timestamp)
        confidence += velocity_score * weights['velocity']
        
        return min(1.0, confidence)
    
    def _calculate_temporal_score(self, chassis_state, target_stage, time_elapsed):
        """Calculate temporal consistency score"""
        if target_stage == chassis_state.current_stage:
            # Same stage - prefer shorter time gaps
            return max(0, 1 - time_elapsed / 60)  # 1 minute decay
        else:
            # Different stage - check transition rules
            rule = self.stage_rules.get_transition_rule(
                chassis_state.current_stage or 0, target_stage)
            min_time, max_time = rule['expected_time_range']
            
            if min_time <= time_elapsed <= max_time:
                return 1.0
            elif time_elapsed < min_time:
                return time_elapsed / min_time  # Partial score for early transition
            else:
                return max(0, 1 - (time_elapsed - max_time) / max_time)
    
    def _calculate_movement_consistency(self, chassis_state, current_position):
        """Calculate movement direction consistency"""
        if not chassis_state.trajectory or len(chassis_state.trajectory) < 2:
            return 0.8  # Neutral score for insufficient data
        
        # Calculate expected next position based on trajectory
        recent_positions = chassis_state.trajectory[-3:]
        
        if len(recent_positions) >= 2:
            # Calculate average velocity vector
            velocity_vectors = []
            for i in range(1, len(recent_positions)):
                dx = recent_positions[i][0] - recent_positions[i-1][0]
                dy = recent_positions[i][1] - recent_positions[i-1][1]
                velocity_vectors.append((dx, dy))
            
            avg_vx = sum(v[0] for v in velocity_vectors) / len(velocity_vectors)
            avg_vy = sum(v[1] for v in velocity_vectors) / len(velocity_vectors)
            
            # Predict next position
            last_pos = recent_positions[-1]
            predicted_pos = (last_pos[0] + avg_vx, last_pos[1] + avg_vy)
            
            # Calculate consistency
            prediction_error = self._calculate_distance(predicted_pos, current_position)
            return max(0, 1 - prediction_error / self.max_tracking_distance)
        
        return 0.8
    
    def _calculate_velocity_consistency(self, chassis_state, detection, timestamp):
        """Calculate velocity consistency score"""
        if not chassis_state.last_position or not chassis_state.last_seen_time:
            return 0.8
        
        time_diff = (timestamp - chassis_state.last_seen_time).total_seconds()
        if time_diff <= 0:
            return 0.8
        
        distance = self._calculate_distance(
            chassis_state.last_position, detection['center'])
        velocity = distance / time_diff
        
        # Check if velocity is reasonable for the stage
        return 1.0 if self.stage_rules.is_valid_velocity(
            chassis_state.current_stage or 1, velocity) else 0.3
    
    def _calculate_visual_similarity(self, features1, features2):
        """Enhanced visual similarity calculation"""
        if not features1 or not features2:
            return 0.5
        
        try:
            similarities = []
            
            # Color histogram comparison
            for channel in ['b', 'g', 'r', 'h', 's', 'v']:
                key = f'color_hist_{channel}'
                if key in features1 and key in features2:
                    hist1 = np.array(features1[key], dtype=np.float32)
                    hist2 = np.array(features2[key], dtype=np.float32)
                    
                    # Normalize histograms
                    hist1 = hist1 / (np.sum(hist1) + 1e-7)
                    hist2 = hist2 / (np.sum(hist2) + 1e-7)
                    
                    similarity = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
                    similarities.append(max(0, similarity))
            
            # Intensity comparison
            if 'mean_intensity' in features1 and 'mean_intensity' in features2:
                intensity_diff = abs(features1['mean_intensity'] - features2['mean_intensity'])
                intensity_sim = max(0, 1 - intensity_diff / 255)
                similarities.append(intensity_sim)
            
            # Edge density comparison
            if 'edge_density' in features1 and 'edge_density' in features2:
                edge_diff = abs(features1['edge_density'] - features2['edge_density'])
                edge_sim = max(0, 1 - edge_diff)
                similarities.append(edge_sim)
            
            return np.mean(similarities) if similarities else 0.5
            
        except Exception:
            return 0.5
    
    def _calculate_distance(self, pos1, pos2):
        """Calculate Euclidean distance between two positions"""
        return math.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)
    
    def _update_chassis_state(self, chassis_id, detection, stage, timestamp):
        """Enhanced chassis state update"""
        chassis_state = self.chassis_registry[chassis_id]
        
        # Update stage if changed
        if chassis_state.current_stage != stage:
            self._record_stage_transition(chassis_state, stage, timestamp)
        
        # Update trajectory
        chassis_state.trajectory.append(detection['center'])
        if len(chassis_state.trajectory) > 20:  # Keep last 20 positions
            chassis_state.trajectory.pop(0)
        
        # Update bbox history
        chassis_state.bbox_history.append(detection['bbox'])
        if len(chassis_state.bbox_history) > 10:
            chassis_state.bbox_history.pop(0)
        
        # Update basic state
        chassis_state.last_position = detection['center']
        chassis_state.last_seen_time = timestamp
        chassis_state.visual_features.update(detection['visual_features'])
        chassis_state.confidence = min(1.0, chassis_state.confidence + 0.1)
        
        # Update movement direction
        if len(chassis_state.trajectory) >= 2:
            last_two = chassis_state.trajectory[-2:]
            dx = last_two[1][0] - last_two[0][0]
            
            if dx > 5:
                chassis_state.movement_direction = 'right'
            elif dx < -5:
                chassis_state.movement_direction = 'left'
            else:
                chassis_state.movement_direction = 'stationary'
    
    def _record_stage_transition(self, chassis_state, new_stage, timestamp):
        """Record stage transition with validation"""
        old_stage = chassis_state.current_stage
        
        if old_stage:
            # Record exit from old stage
            exit_time = chassis_state.last_seen_time
            duration = (exit_time - chassis_state.entry_time).total_seconds()
            
            chassis_state.stage_history.append({
                'stage': old_stage,
                'entry_time': chassis_state.entry_time,
                'exit_time': exit_time,
                'duration': duration
            })
            
            # Remove from old stage registry
            if chassis_state.id in self.stage_registry[old_stage]:
                self.stage_registry[old_stage].remove(chassis_state.id)
        
        # Update to new stage
        chassis_state.current_stage = new_stage
        chassis_state.entry_time = timestamp
        
        # Add to new stage registry
        if chassis_state.id not in self.stage_registry[new_stage]:
            self.stage_registry[new_stage].append(chassis_state.id)
        
        # Validate transition
        if old_stage and not self.stage_rules.is_valid_transition(
            old_stage, new_stage, duration):
            self.anomalies.append({
                'type': 'invalid_transition',
                'chassis_id': chassis_state.id,
                'from_stage': old_stage,
                'to_stage': new_stage,
                'duration': duration,
                'timestamp': timestamp
            })

    def _create_new_chassis(self, chassis_id, detection, stage, timestamp):
        """Create new chassis entry"""
        new_chassis = ChassisState(
            id=chassis_id,
            current_stage=stage,
            last_seen_time=timestamp,
            entry_time=timestamp,
            visual_features=detection['visual_features'],
            confidence=detection.get('confidence', 0.7),
            status='active',
            stage_history=[],
            last_position=detection['center'],
            movement_direction='unknown',
            expected_transformations=[],
            trajectory=[detection['center']],
            velocity=0.0,
            bbox_history=[detection['bbox']]
        )
        
        self.chassis_registry[chassis_id] = new_chassis
        self.stage_registry[stage].append(chassis_id)
        self.last_detection_time[chassis_id] = timestamp
        
        # Log new chassis creation
        print(f"Created new chassis {chassis_id} at stage {stage}")

    def _check_missing_chassis(self, timestamp):
        """Check for chassis that haven't been seen for too long"""
        missing_chassis = []
        
        for chassis_id, chassis_state in self.chassis_registry.items():
            if chassis_state.status != 'active':
                continue
            
            time_elapsed = (timestamp - chassis_state.last_seen_time).total_seconds()
            
            if time_elapsed > self.missing_timeout:
                chassis_state.status = 'removed'
                missing_chassis.append(chassis_id)
                
                # Remove from stage registry
                if chassis_state.current_stage:
                    if chassis_id in self.stage_registry[chassis_state.current_stage]:
                        self.stage_registry[chassis_state.current_stage].remove(chassis_id)
                
                # Record anomaly if chassis disappeared unexpectedly
                if chassis_state.current_stage and chassis_state.current_stage < 4:
                    self.anomalies.append({
                        'type': 'unexpected_disappearance',
                        'chassis_id': chassis_id,
                        'stage': chassis_state.current_stage,
                        'last_seen': chassis_state.last_seen_time,
                        'timestamp': timestamp
                    })
        
        if missing_chassis:
            print(f"Marked {len(missing_chassis)} chassis as removed: {missing_chassis}")

    def _update_velocities(self, timestamp):
        """Update velocity calculations for all active chassis"""
        for chassis_state in self.chassis_registry.values():
            if chassis_state.status != 'active' or len(chassis_state.trajectory) < 2:
                continue
            
            # Calculate velocity over last few positions
            positions = chassis_state.trajectory[-self.velocity_smoothing:]
            
            if len(positions) >= 2:
                total_distance = 0
                time_points = []
                
                # Estimate time points (assuming regular intervals)
                time_interval = 1.0  # 1 second between measurements
                for i in range(len(positions)):
                    time_points.append(timestamp.timestamp() - (len(positions) - 1 - i) * time_interval)
                
                # Calculate distances
                for i in range(1, len(positions)):
                    distance = self._calculate_distance(positions[i-1], positions[i])
                    total_distance += distance
                
                # Calculate velocity (pixels per second)
                time_span = time_points[-1] - time_points[0]
                chassis_state.velocity = total_distance / max(time_span, 0.1)

    def _detect_anomalies(self, timestamp):
        """Detect various types of anomalies"""
        # Check for stuck chassis
        for chassis_id, chassis_state in self.chassis_registry.items():
            if chassis_state.status != 'active':
                continue
            
            # Check if chassis has been in same position too long
            if (len(chassis_state.trajectory) >= 5 and
                chassis_state.current_stage and
                chassis_state.entry_time):
                
                stage_duration = (timestamp - chassis_state.entry_time).total_seconds()
                
                # Check if stuck in stage
                rule = self.stage_rules.get_transition_rule(
                    chassis_state.current_stage, chassis_state.current_stage + 1)
                max_expected_time = rule['expected_time_range'][1]
                
                if stage_duration > max_expected_time * 1.5:  # 150% of max expected
                    chassis_state.status = 'stuck'
                    self.anomalies.append({
                        'type': 'stuck_chassis',
                        'chassis_id': chassis_id,
                        'stage': chassis_state.current_stage,
                        'duration': stage_duration,
                        'timestamp': timestamp
                    })

    def get_chassis_count_by_stage(self):
        """Get current count of chassis by stage"""
        counts = {}
        for stage, chassis_list in self.stage_registry.items():
            # Only count active chassis
            active_count = sum(1 for chassis_id in chassis_list 
                             if (chassis_id in self.chassis_registry and 
                                 self.chassis_registry[chassis_id].status == 'active'))
            counts[stage] = active_count
        return counts

    def get_chassis_details(self, chassis_id):
        """Get detailed information about a specific chassis"""
        if chassis_id not in self.chassis_registry:
            return None
        
        chassis = self.chassis_registry[chassis_id]
        
        details = {
            'id': chassis.id,
            'current_stage': chassis.current_stage,
            'status': chassis.status,
            'confidence': chassis.confidence,
            'last_seen': chassis.last_seen_time.isoformat(),
            'entry_time': chassis.entry_time.isoformat() if chassis.entry_time else None,
            'movement_direction': chassis.movement_direction,
            'velocity': chassis.velocity,
            'stage_history': chassis.stage_history,
            'trajectory_length': len(chassis.trajectory),
            'visual_features_keys': list(chassis.visual_features.keys())
        }
        
        return details

    def export_tracking_data(self):
        """Export all tracking data for analysis"""
        export_data = {
            'chassis_registry': {},
            'stage_counts': self.get_chassis_count_by_stage(),
            'daily_counts': dict(self.daily_counts),
            'anomalies': self.anomalies,
            'export_timestamp': datetime.now().isoformat()
        }
        
        # Convert chassis data to serializable format
        for chassis_id, chassis_state in self.chassis_registry.items():
            export_data['chassis_registry'][chassis_id] = {
                'id': chassis_state.id,
                'current_stage': chassis_state.current_stage,
                'last_seen_time': chassis_state.last_seen_time.isoformat(),
                'entry_time': chassis_state.entry_time.isoformat() if chassis_state.entry_time else None,
                'confidence': chassis_state.confidence,
                'status': chassis_state.status,
                'stage_history': chassis_state.stage_history,
                'movement_direction': chassis_state.movement_direction,
                'velocity': chassis_state.velocity,
                'trajectory': chassis_state.trajectory,
                'bbox_history': chassis_state.bbox_history
            }
        
        return export_data

    def cleanup_old_data(self, max_age_hours=24):
        """Clean up old chassis data to prevent memory issues"""
        cutoff_time = datetime.now() - timedelta(hours=max_age_hours)
        
        chassis_to_remove = []
        for chassis_id, chassis_state in self.chassis_registry.items():
            if chassis_state.last_seen_time < cutoff_time:
                chassis_to_remove.append(chassis_id)
        
        for chassis_id in chassis_to_remove:
            chassis_state = self.chassis_registry[chassis_id]
            
            # Remove from stage registry
            if chassis_state.current_stage:
                if chassis_id in self.stage_registry[chassis_state.current_stage]:
                    self.stage_registry[chassis_state.current_stage].remove(chassis_id)
            
            # Remove from main registry
            del self.chassis_registry[chassis_id]
            
            # Remove from detection time tracking
            if chassis_id in self.last_detection_time:
                del self.last_detection_time[chassis_id]
        
        print(f"Cleaned up {len(chassis_to_remove)} old chassis records")

class AssemblyLineMonitor:
    """Main monitoring system that combines detection and tracking"""
    
    def __init__(self):
        self.detector = ChassisDetector()
        self.tracker = ChassisTracker()
        self.stage_definitions = {
            1: {'name': 'Entry', 'region': (0, 0, 200, 480)},
            2: {'name': 'Pre-Assembly', 'region': (200, 0, 200, 480)},
            3: {'name': 'Main Assembly', 'region': (400, 0, 200, 480)},
            4: {'name': 'Exit', 'region': (600, 0, 200, 480)}
        }
        
        # Performance metrics
        self.processing_times = deque(maxlen=100)
        self.detection_counts = deque(maxlen=100)
        
    def process_frame(self, frame, timestamp):
        """Process a single frame and return results"""
        start_time = time.time()
        
        results = {
            'detections_by_stage': {},
            'tracked_chassis': {},
            'stage_counts': {},
            'anomalies': [],
            'debug_frame': None
        }
        
        # Process each stage
        for stage, stage_info in self.stage_definitions.items():
            # Extract region of interest
            x, y, w, h = stage_info['region']
            roi = frame[y:y+h, x:x+w]
            
            # Detect chassis in this region
            detections, debug_roi = self.detector.detect_chassis(roi, timestamp, stage_info)
            
            # Adjust detection coordinates to full frame
            adjusted_detections = []
            for detection in detections:
                adj_detection = detection.copy()
                bbox = list(detection['bbox'])
                bbox[0] += x  # Adjust x coordinate
                bbox[1] += y  # Adjust y coordinate
                adj_detection['bbox'] = tuple(bbox)
                adj_detection['center'] = (
                    detection['center'][0] + x,
                    detection['center'][1] + y
                )
                adjusted_detections.append(adj_detection)
            
            # Track chassis
            tracked = self.tracker.process_detections(adjusted_detections, stage, timestamp)
            
            results['detections_by_stage'][stage] = {
                'detections': adjusted_detections,
                'tracked': tracked,
                'count': len(adjusted_detections)
            }
        
        # Get overall tracking results
        results['stage_counts'] = self.tracker.get_chassis_count_by_stage()
        results['tracked_chassis'] = {
            chassis_id: self.tracker.get_chassis_details(chassis_id)
            for chassis_id in list(self.tracker.chassis_registry.keys())[:10]  # Limit for performance
        }
        results['anomalies'] = self.tracker.anomalies[-10:]  # Recent anomalies
        
        # Create debug visualization
        results['debug_frame'] = self._create_debug_visualization(frame, results)
        
        # Update performance metrics
        processing_time = time.time() - start_time
        self.processing_times.append(processing_time)
        
        total_detections = sum(stage_data['count'] for stage_data in results['detections_by_stage'].values())
        self.detection_counts.append(total_detections)
        
        return results
    
    def _create_debug_visualization(self, frame, results):
        """Create comprehensive debug visualization"""
        debug_frame = frame.copy()
        
        # Draw stage boundaries
        for stage, stage_info in self.stage_definitions.items():
            x, y, w, h = stage_info['region']
            cv2.rectangle(debug_frame, (x, y), (x+w, y+h), (255, 255, 255), 1)
            cv2.putText(debug_frame, f"Stage {stage}", (x+5, y+20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw detections and tracking info
        for stage, stage_data in results['detections_by_stage'].items():
            color = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0)][stage-1]
            
            for detection, chassis_id in stage_data['tracked']:
                x, y, w, h = detection['bbox']
                cv2.rectangle(debug_frame, (x, y), (x+w, y+h), color, 2)
                cv2.circle(debug_frame, detection['center'], 5, color, -1)
                
                # Add chassis ID and info
                info_text = f"{chassis_id} ({detection.get('confidence', 0):.2f})"
                cv2.putText(debug_frame, info_text, (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Add summary information
        summary_text = []
        for stage, count in results['stage_counts'].items():
            summary_text.append(f"Stage {stage}: {count}")
        
        y_pos = 30
        for text in summary_text:
            cv2.putText(debug_frame, text, (10, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y_pos += 25
        
        # Add anomaly count
        anomaly_count = len(results['anomalies'])
        if anomaly_count > 0:
            cv2.putText(debug_frame, f"Anomalies: {anomaly_count}", (10, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        return debug_frame
    
    def get_performance_metrics(self):
        """Get system performance metrics"""
        if not self.processing_times:
            return {}
        
        return {
            'avg_processing_time': np.mean(self.processing_times),
            'max_processing_time': np.max(self.processing_times),
            'avg_detections_per_frame': np.mean(self.detection_counts) if self.detection_counts else 0,
            'fps': 1.0 / np.mean(self.processing_times),
            'total_chassis_tracked': len(self.tracker.chassis_registry),
            'active_chassis': sum(1 for c in self.tracker.chassis_registry.values() if c.status == 'active')
        }
    
    def cleanup(self):
        """Perform system cleanup"""
        self.tracker.cleanup_old_data()
        
        # Clear old performance data
        if len(self.processing_times) > 50:
            self.processing_times.clear()
        if len(self.detection_counts) > 50:
            self.detection_counts.clear()

# Example usage and main execution
if __name__ == "__main__":
    # Create monitor instance
    monitor = AssemblyLineMonitor()
    
    # Example of processing a video file
    def process_video_file(video_path):
        cap = cv2.VideoCapture(video_path)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            timestamp = datetime.now()
            results = monitor.process_frame(frame, timestamp)
            
            # Display results
            cv2.imshow('Assembly Line Monitor', results['debug_frame'])
            
            # Print summary
            print(f"Frame processed - Detections: {sum(s['count'] for s in results['detections_by_stage'].values())}")
            for stage, count in results['stage_counts'].items():
                print(f"  Stage {stage}: {count} chassis")
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Print final performance metrics
        metrics = monitor.get_performance_metrics()
        print("Performance Metrics:")
        for key, value in metrics.items():
            print(f"  {key}: {value}")
    
    # Process video if path is provided
    import sys
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
        process_video_file(video_path)
    else:
        print("Usage: python chassis_tracker.py <video_path>")
        print("Or integrate the AssemblyLineMonitor class into your application")