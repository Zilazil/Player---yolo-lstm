from controller import Robot, Camera, GPS, Compass
import cv2
import numpy as np
from ultralytics import YOLO
import struct
import math
import os
from collections import deque
try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    

robot = Robot()
timestep = int(robot.getBasicTimeStep())


wheels = [
    robot.getDevice("wheel0_joint"),
    robot.getDevice("wheel1_joint"), 
    robot.getDevice("wheel2_joint")
]

for wheel in wheels:
    wheel.setPosition(float('inf'))
    wheel.setVelocity(0.0)


camera = robot.getDevice("camera")
camera.enable(timestep)

emitter = robot.getDevice("emitter")
receiver = robot.getDevice("receiver")
receiver.enable(timestep)


try:
    gps = robot.getDevice("gps")
    gps.enable(timestep)
    compass = robot.getDevice("compass")
    compass.enable(timestep)
except:
    gps = None
    compass = None

# AItry
model_path = "D:\\hold\\controllers\\best_metrics\\best.pt"
model = YOLO(model_path)

# this for single ball only
byte_tracker_config = """tracker_type: bytetrack
track_high_thresh: 0.8 
track_low_thresh: 0.5   
new_track_thresh: 0.8   
track_buffer: 10        
match_thresh: 0.8       
aspect_ratio_thresh: 5.0
min_box_area: 1
mot20: False
fuse_score: True
"""

tracker_config_path = "D:\\hold\\controllers\\bytetracker.yaml"
try:
    with open(tracker_config_path, 'w') as f:
        f.write(byte_tracker_config)
    
except Exception as e:
    print(f"Error : {e}")




PROCESSING_INTERVAL = 3  
YOLO_PROCESS_INTERVAL = 2  


WHEEL_RADIUS = 0.063
DISTANCE_WHEEL_TO_ROBOT_CENTRE = 0.1826


FORWARD_SPEED = 1.5
ROTATION_SPEED = 2.0
APPROACH_SPEED = 1.0
KICK_SPEED = 2.5
ESCAPE_SPEED = 2.0
STRAFE_SPEED = 1.0

def move_robot(vx, vy, omega):
    """kinematics"""
    vx /= WHEEL_RADIUS
    vy /= WHEEL_RADIUS  
    omega *= DISTANCE_WHEEL_TO_ROBOT_CENTRE / WHEEL_RADIUS
    
    wheels[0].setVelocity(vy - omega)
    wheels[1].setVelocity(-math.sqrt(0.75) * vx - 0.5 * vy - omega)
    wheels[2].setVelocity(math.sqrt(0.75) * vx - 0.5 * vy - omega)

def stop():
    for wheel in wheels:
        wheel.setVelocity(0.0)

def move_forward(speed=FORWARD_SPEED):
    move_robot(speed, 0, 0)

def move_backward(speed=ESCAPE_SPEED):
    move_robot(-speed, 0, 0)

def rotate_left(speed=ROTATION_SPEED):
    move_robot(0, 0, speed)

def rotate_right(speed=ROTATION_SPEED):
    move_robot(0, 0, -speed)

def strafe_left(speed=STRAFE_SPEED):
    move_robot(0, speed, 0)

def strafe_right(speed=STRAFE_SPEED):
    move_robot(0, -speed, 0)

HOME_GOAL_X_MIN = -7.2
HOME_GOAL_X_MAX = -6.8
HOME_GOAL_Y_MIN = -1.2
HOME_GOAL_Y_MAX = 1.2

AWAY_GOAL_X_MIN = 6.8
AWAY_GOAL_X_MAX = 7.2
AWAY_GOAL_Y_MIN = -1.2
AWAY_GOAL_Y_MAX = 1.2

SAFE_X_MIN = -6.5
SAFE_X_MAX = 6.5
SAFE_Y_MIN = -4.0
SAFE_Y_MAX = 4.0

def is_in_goal_area(x, y):
    if (HOME_GOAL_X_MIN <= x <= HOME_GOAL_X_MAX and 
        HOME_GOAL_Y_MIN <= y <= HOME_GOAL_Y_MAX):
        return True, "home_goal"
    if (AWAY_GOAL_X_MIN <= x <= AWAY_GOAL_X_MAX and 
        AWAY_GOAL_Y_MIN <= y <= AWAY_GOAL_Y_MAX):
        return True, "away_goal"
    return False, "safe"

def is_approaching_boundary(x, y):
    if x < SAFE_X_MIN:
        return "too_close_home_goal"
    elif x > SAFE_X_MAX:
        return "too_close_away_goal"
    elif y < SAFE_Y_MIN:
        return "too_close_bottom"
    elif y > SAFE_Y_MAX:
        return "too_close_top"
    return None

def get_robot_orientation():
    if compass:
        compass_values = compass.getValues()
        return math.atan2(compass_values[0], compass_values[1])
    return 0

def smart_boundary_avoidance_robotino(robot_x, robot_y, boundary_violation, ball_detected, ball_x, ball_size, width):
    
    if not ball_detected:
        if boundary_violation == "too_close_home_goal":
            move_robot(0.5, STRAFE_SPEED, 0)
            return "avoiding_home_goal_no_ball"
        elif boundary_violation == "too_close_away_goal":
            move_robot(0.5, -STRAFE_SPEED, 0)
            return "avoiding_away_goal_no_ball"
        elif boundary_violation == "too_close_bottom":
            move_robot(0.3, STRAFE_SPEED, 0)
            return "avoiding_bottom"
        elif boundary_violation == "too_close_top":
            move_robot(0.3, -STRAFE_SPEED, 0)
            return "avoiding_top"
        else:
            move_robot(0, 0, ROTATION_SPEED * 0.7)
            return "searching_no_ball"
    
    center_x = width / 2
    error_x = ball_x - center_x if ball_x else 0
    
    if boundary_violation == "too_close_home_goal":
        if error_x > 50:
            move_robot(APPROACH_SPEED * 0.4, STRAFE_SPEED * 0.6, 0)
            return "avoiding_home_toward_ball"
        else:
            move_forward(APPROACH_SPEED * 0.3)
            return "cautious_approach_home"
            
    elif boundary_violation == "too_close_away_goal":
        if error_x < -50:
            move_robot(APPROACH_SPEED * 0.4, -STRAFE_SPEED * 0.6, 0)
            return "avoiding_away_toward_ball"
        else:
            move_forward(APPROACH_SPEED * 0.3)
            return "cautious_approach_away"
            
    elif boundary_violation == "too_close_bottom":
        if abs(error_x) < 100:
            move_robot(APPROACH_SPEED * 0.5, STRAFE_SPEED * 0.5, 0)
        else:
            move_robot(APPROACH_SPEED * 0.3, STRAFE_SPEED * 0.7, 0)
        return "avoiding_bottom_with_ball"
        
    elif boundary_violation == "too_close_top":
        if abs(error_x) < 100:
            move_robot(APPROACH_SPEED * 0.5, -STRAFE_SPEED * 0.5, 0)
        else:
            move_robot(APPROACH_SPEED * 0.3, -STRAFE_SPEED * 0.7, 0)
        return "avoiding_top_with_ball"
    
    return "tracking_ball"

def escape_goal_area_robotino(goal_type, escape_timer):
    if escape_timer < 10:
        move_backward(ESCAPE_SPEED)
        return f"escaping_{goal_type}_backward"
    elif escape_timer < 20:
        if goal_type == "home_goal":
            move_robot(-ESCAPE_SPEED * 0.7, STRAFE_SPEED, 0)
        else:
            move_robot(-ESCAPE_SPEED * 0.7, -STRAFE_SPEED, 0)
        return f"escaping_{goal_type}_diagonal"
    else:
        if goal_type == "home_goal":
            rotate_right(ROTATION_SPEED * 0.8)
        else:
            rotate_left(ROTATION_SPEED * 0.8)
        return f"escaping_{goal_type}_rotate"

def is_escape_complete(robot_x, robot_y, goal_type):
    if goal_type == "home_goal":
        return robot_x > HOME_GOAL_X_MAX + 0.5
    else:
        return robot_x < AWAY_GOAL_X_MIN - 0.5

def get_safe_search_direction(robot_x, robot_y):
    if robot_x < -5.0:
        return "right"
    elif robot_x > 5.0:
        return "left"
    else:
        return "alternate"


class FastLSTMPredictor:
    def __init__(self, lookback=5, lookahead=2):  
        self.lookback = lookback
        self.lookahead = lookahead
        self.history = deque(maxlen=lookback)
        self.prediction_buffer = deque(maxlen=3)  
        self.last_prediction = None
        
    def update(self, x, y, r):
        self.history.append([x, y, r])
        
        
        if len(self.history) >= 2:
            
            dx = x - self.history[-2][0]
            dy = y - self.history[-2][1]
            dr = r - self.history[-2][2]
            
            predictions = []
            for i in range(1, self.lookahead + 1):
                pred_x = x + dx * i * 0.5 
                pred_y = y + dy * i * 0.5
                pred_r = max(10, min(200, r + dr * i * 0.3))  
                predictions.append([pred_x, pred_y, pred_r])
            
            self.prediction_buffer.append(predictions)
            
            
            if len(self.prediction_buffer) > 0:
                self.last_prediction = np.mean(self.prediction_buffer, axis=0)
                return self.last_prediction
        
        return None
    
    def reset(self):
        self.history.clear()
        self.prediction_buffer.clear()
        self.last_prediction = None


def detect_ball_fast(image, width, height, frame_count):
    
    
    if frame_count % YOLO_PROCESS_INTERVAL != 0:
        return False, False, None, None, 0, 0, None
    
    img = np.frombuffer(image, dtype=np.uint8).reshape((height, width, 4))
    img_bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    
    has_ball = has_goal = False
    ball_x = ball_y = None
    ball_radius = confidence = 0
    track_id = None
    
    try:
        
        results = model(img_bgr, verbose=False, conf=0.8, classes=[0, 1])  
        
        if hasattr(results[0], 'boxes') and results[0].boxes is not None:
            
            best_ball_conf = 0
            best_ball = None
            
            for box in results[0].boxes:
                class_id = int(box.cls[0])
                conf = box.conf[0].cpu().numpy()
                
                if conf > 0.8:  
                    if class_id == 0:  
                        if conf > best_ball_conf:
                            best_ball_conf = conf
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                            ball_x = (x1 + x2) / 2
                            ball_y = (y1 + y2) / 2
                            ball_radius = ((x2 - x1) + (y2 - y1)) / 4
                            confidence = conf
                            has_ball = True
                            
                            track_id = 1
                    
                    elif class_id == 1:  
                        has_goal = True
            
            
            if has_ball:
                return has_ball, has_goal, ball_x, ball_y, ball_radius, confidence, track_id
    
    except Exception as e:
        print(f"error: {e}")
    
    return False, False, None, None, 0, 0, None

def get_predicted_target(ball_x, ball_y, ball_radius, lstm_predictions):
    
    if lstm_predictions is not None and len(lstm_predictions) > 0:
        
        pred_x, pred_y, pred_r = lstm_predictions[0]
        if (0 <= pred_x <= 640 and 0 <= pred_y <= 480 and pred_r > 5 and pred_r < 200):
            return pred_x, pred_y, True
    
    return ball_x, ball_y, False


lstm_predictor = FastLSTMPredictor()


frame_count = ball_lost_count = kick_timer = escape_timer = 0
max_ball_lost_count = 10  
current_track_id = None
last_ball_x = last_ball_y = last_ball_radius = 0
approach_mode = kick_mode = in_goal_area_flag = False
behavior_state = "searching"
teammate_has_ball = teammate_has_goal = False
current_boundary_violation = escape_goal_type = None
lstm_predictions = None
using_prediction = False
kick_cooldown = 0



try:
    while robot.step(timestep) != -1:
        frame_count += 1
        
        
        if kick_cooldown > 0:
            kick_cooldown -= 1
        
        
        if frame_count % PROCESSING_INTERVAL != 0:
            
            continue
        
        
        robot_x = robot_y = 0
        if gps:
            robot_pos = gps.getValues()
            robot_x, robot_y = robot_pos[0], robot_pos[1]
        
        in_goal_area_flag, goal_type = is_in_goal_area(robot_x, robot_y)
        current_boundary_violation = is_approaching_boundary(robot_x, robot_y)
        
        
        image = camera.getImage()
        width, height = camera.getWidth(), camera.getHeight()
        has_ball, has_goal, ball_x, ball_y, ball_radius, confidence, track_id = detect_ball_fast(image, width, height, frame_count)
        
        reliable_has_ball = has_ball and confidence > 0.8  
        
        
        if reliable_has_ball:
            if current_track_id != track_id:
                print(f"ball detected with confidence: {confidence:.2f}")
                lstm_predictor.reset()
                current_track_id = track_id
            
            lstm_predictions = lstm_predictor.update(ball_x, ball_y, ball_radius)
            ball_lost_count = 0
            last_ball_x, last_ball_y, last_ball_radius = ball_x, ball_y, ball_radius
        else:
            ball_lost_count += 1
            if ball_lost_count > max_ball_lost_count:
                current_track_id = None
                lstm_predictor.reset()
        
        
        try:
            message = struct.pack('??', reliable_has_ball, has_goal)
            emitter.send(message)
        except:
            pass
        
        while receiver.getQueueLength() > 0:
            try:
                message = receiver.getData()
                if len(message) >= 2:
                    teammate_has_ball, teammate_has_goal = struct.unpack('??', message[:2])
            except:
                pass
            receiver.nextPacket()
        
        
        if teammate_has_ball and teammate_has_goal:
            if reliable_has_ball and not has_goal:
                should_track = False
                priority_reason = " TEAMMATE HAS BALL+GOAL - I STOP"
            elif reliable_has_ball and has_goal:
                should_track = True
                priority_reason = " BOTH HAVE BALL+GOAL - both track"
            else:
                should_track = False
                priority_reason = " Teammate has ball+goal, I search"
        elif reliable_has_ball and not teammate_has_ball:
            should_track = True
            priority_reason = " I have ball, teammate doesn't"
        elif reliable_has_ball and teammate_has_ball:
            should_track = True
            priority_reason = " Both have ball - both track"
        elif not reliable_has_ball and not teammate_has_ball:
            should_track = False
            priority_reason = " No one has ball - searching"
        elif not reliable_has_ball and teammate_has_ball:
            should_track = False
            priority_reason = " Teammate has ball, I search"
        else:
            should_track = reliable_has_ball
            priority_reason = " Default: tracking" if reliable_has_ball else " Default: searching"
        
        
        
        
        if in_goal_area_flag:
            escape_timer += 1
            if escape_timer == 1:
                stop()
                escape_goal_type = goal_type
                print(f"CRITICAL: Robot in {goal_type} area! ESCAPING...")
            
            behavior_state = escape_goal_area_robotino(escape_goal_type, escape_timer)
            escape_complete = is_escape_complete(robot_x, robot_y, escape_goal_type)
            
            if escape_timer > 25 or escape_complete:
                escape_timer = 0
                in_goal_area_flag = False
                escape_goal_type = None
                print("escape completed")
            continue
        
        
        elif current_boundary_violation and not in_goal_area_flag:
            escape_timer = 0
            behavior_state = smart_boundary_avoidance_robotino(
                robot_x, robot_y, current_boundary_violation, 
                reliable_has_ball, ball_x or 0, ball_radius, width
            )
            print(f"Boundary: {current_boundary_violation}")
        
        
        elif kick_mode and kick_cooldown == 0:
            kick_timer += 1
            move_forward(KICK_SPEED)
            behavior_state = "kicking"
            if kick_timer > 20:
                kick_mode = False
                kick_timer = 0
                kick_cooldown = 30
                print("Kick completed - cooling down")
            continue
        
        
        elif teammate_has_ball and teammate_has_goal and reliable_has_ball and not has_goal:
            stop()
            behavior_state = "stopped"
            approach_mode = False
            print(f" {priority_reason}")
        
        
        elif should_track and reliable_has_ball and not current_boundary_violation and kick_cooldown == 0:
            center_x = width / 2
            target_x, target_y, using_prediction = get_predicted_target(ball_x, ball_y, ball_radius, lstm_predictions)
            error_x = target_x - center_x
            
            print(f"{priority_reason}")
            print(f"   Confidence: {confidence:.2f} | Target: x={target_x:.0f}, error={error_x:+.0f}px")
            
            if ball_radius > 50 and kick_cooldown == 0:
                print("    KICKING! Ball very close")
                move_forward(KICK_SPEED)
                behavior_state = "kicking"
                kick_mode = True
                kick_timer = 0
            
            elif ball_radius > 25:
                print("    APPROACHING: Ball close")
                move_forward(APPROACH_SPEED)
                behavior_state = "approaching"
                approach_mode = True
            
            else:
                if abs(error_x) < 50:
                    print("  TRACKING: Target centered")
                    move_forward(FORWARD_SPEED)
                    behavior_state = "tracking"
                else:
                    if error_x > 0:
                        print("    CENTERING: Turning right")
                        rotate_right(ROTATION_SPEED)
                        behavior_state = "turning_right"
                    else:
                        print("    CENTERING: Turning left")
                        rotate_left(ROTATION_SPEED)
                        behavior_state = "turning_left"
        
        else:
            
            behavior_state = "searching"
            
            if ball_lost_count < 10 and approach_mode:
                print("SEARCHING: Continuing approach briefly")
                move_forward(APPROACH_SPEED * 0.8)
                approach_mode = ball_lost_count < 5
            elif ball_lost_count < 20 and last_ball_x > 0:
                if last_ball_x > width / 2:
                    print("SEARCHING: Right (memory)")
                    rotate_right(ROTATION_SPEED * 0.8)
                else:
                    print(" SEARCHING: Left (memory)")
                    rotate_left(ROTATION_SPEED * 0.8)
            else:
                safe_direction = get_safe_search_direction(robot_x, robot_y)
                if safe_direction == "right":
                    print(" SEARCHING: Safe right")
                    rotate_right(ROTATION_SPEED * 0.8)
                elif safe_direction == "left":
                    print(" SEARCHING: Safe left")
                    rotate_left(ROTATION_SPEED * 0.8)
                else:
                    if frame_count % 200 < 100:
                        print(" SEARCHING: Systematic right")
                        rotate_right(ROTATION_SPEED * 0.8)
                    else:
                        print(" SEARCHING: Systematic left")
                        rotate_left(ROTATION_SPEED * 0.8)
        
        
        if frame_count % 60 == 0:
            my_vision = f"Me: Ball:{reliable_has_ball} Goal:{has_goal}"
            teammate_vision = f"Teammate: Ball:{teammate_has_ball} Goal:{teammate_has_goal}"
            position_info = f"Pos: ({robot_x:.1f}, {robot_y:.1f})"
            cooldown_info = f"Cooldown: {kick_cooldown}" if kick_cooldown > 0 else "Ready"
            
            print(f" {behavior_state.upper()} | {my_vision} | {teammate_vision}")
            print(f"    {position_info} | Boundary: {current_boundary_violation or 'safe'} | {cooldown_info}")

except KeyboardInterrupt:
    print(" Simulation interrupted by user")

finally:
    stop()
    print(" Cleanup completed - Robotino stopped")