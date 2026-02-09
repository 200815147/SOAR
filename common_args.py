from enum import Enum, IntEnum, unique


@unique
class LOGLEVEL(Enum):
    INFO = 0
    WARN = 1

@unique
class MapState(Enum):
    EMPTY = 0
    SHELF_EMPTY = 1

@unique
class RobotState(Enum):
    PICK = 0
    QUEUE = 1
    RETURN = 2
    DELIVER = 3
    END = 4

@unique
class Priority(IntEnum):
    FINISH = 0
    ORDER = 1
    ROBOT = 2
    RESCHEDULE = 3

@unique
class Event(IntEnum):
    ORDER = -1
    FINISH_RETURN = 0
    DECIDE_PICK = 1
    FINISH_PICK = 2
    DECIDE_DELIVER = 3
    FINISH_DELIVER = 4
    DECIDE_RETURN = 5
    FINISH_QUEUE = 6
    DECIDE = 7

class env_attr:
    x_max = None
    y_max = None
    n_map_state = 5 

    n_robots = None
    n_robot_state = len(RobotState)

    n_workstations = None

    n_shelves = None
    n_sku_types = None
    
    inf = 1000000
    max_frame = 5000000

if __name__ == "__main__":
    pass