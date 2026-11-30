# One pixel a chain-of-thought model pointed at, in the frame the backend sent
# to the model (VlaCoT.frame_width x frame_height), not necessarily the camera
# frame. Scale by image_width / frame_width before drawing on a camera image.

# What the model said about this channel. Values used by LightNav pointing
# checkpoints: none (channel absent), point, not_visible, rot_left, rot_right,
# stop. Free text so that later CoT formats need no message change.
string state

# False when the channel carries no pixel (state none / not_visible / rot_*).
bool has_pixel
float32 u
float32 v

# True when the encoded value sits on a boundary cell, i.e. "at that edge or
# beyond it".
bool clamped
