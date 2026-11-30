# The intermediate reasoning a backend emitted together with one trajectory.
#
# header.stamp is the observation stamp, identical to the VlaTrajectory
# produced from the same frame, so a consumer pairs the two by stamp.
std_msgs/Header header
string backend_name

# Pixel frame the points refer to: the image the backend sent to the model.
uint32 frame_width
uint32 frame_height

# Action target (where the model intends to go) and the object it attends to.
CotPoint apos
CotPoint opos

# The model's raw output tokens for this step, for debugging and replay checks.
string raw_text

# The model predicted its stop action on this step.
bool stop

# Server-side latency of this step in milliseconds, 0 when unknown.
float32 latency_ms
