# Gestures VoxWear understands

VoxWear recognises the 34 hand shapes of the HaGRIDv2 dataset. Each one is mapped to a sentence in `src/voxwear/intents.py`. You can edit that mapping freely, without retraining.

**How to use it live (`python main.py`):**

- Hold one gesture **steady for about 1 second**, in front of your chest and inside the camera view.
- The top line turns **green** with the gesture name and its sentence. VoxWear then speaks the sentence once.
- **Orange "Hold still…"** means it is not yet 70 % sure. Keep the hand still, or move it closer to the camera.
- To repeat the same sentence, drop your hand or show another gesture, then sign again.
- VoxWear tracks **one hand**, so the one-handed gestures below work best.

The drawing `docs/figures/class_skeletons.png` shows one real example of every gesture.

## Best one-handed gestures (start with these)

| Gesture | How to make it | VoxWear says |
|---|---|---|
| `palm` | Open hand, fingers spread, palm towards the camera | Hello! |
| `like` | Thumbs up | Yes. |
| `dislike` | Thumbs down | No. |
| `ok` | Thumb and index finger touch in a circle, other fingers up | Okay, that's fine. |
| `stop` | Flat hand, fingers **together**, palm towards the camera | Please stop. |
| `stop_inverted` | Same flat hand, fingers pointing **down** | Please wait a moment. |
| `fist` | Closed fist | I am in pain. (repeated → asks for a nurse or doctor) |
| `grip` | Hand curled as if holding a bottle or cup | I would like some water. |
| `grabbing` | Fingers bent like a claw, as if grabbing something | Could you give me that? |
| `call` | Thumb and little finger out ("phone") | Please call someone for me. |
| `mute` | Index finger up in front of the lips ("shh") | Could you please be quiet? |
| `point` | Index finger pointing sideways | Look over there. |
| `little_finger` | Only the little finger up | I need to use the restroom. |
| `rock` | Index and little finger up | I'm feeling great! |
| `three_gun` | Thumb up, index and middle finger pointing forward ("finger gun") | Which way should I go? |
| `thumb_index` | Thumb and index finger apart, like showing a small size | Just a little, please. |
| `thumb_index2` | Thumb and index variant (see the drawing; often confused with `thumb_index`) | How much does it cost? |

## Numbers

| Gesture | How to make it | VoxWear says |
|---|---|---|
| `one` | Index finger up | One. |
| `peace` / `peace_inverted` | V sign (palm towards / away from the camera) | Two. |
| `two_up` / `two_up_inverted` | Index and middle finger up, held together | Two. |
| `three`, `three2`, `three3` | Three fingers up, three different finger combinations (see the drawing) | Three. |
| `four` | Four fingers up, thumb folded | Four. |

## Two-handed gestures (weaker live, because VoxWear sees one hand)

| Gesture | How to make it | VoxWear says |
|---|---|---|
| `hand_heart` / `hand_heart2` | Heart shape with the hands | Thank you so much. / Thank you, I appreciate it. |
| `holy` | Palms pressed together ("please") | Please, I need your help. |
| `timeout` | Hands in a "T" | I need a short break. |
| `xsign` | Forearms or hands crossed in an "X" | Cancel that, please. |
| `take_picture` | Fingers framing a rectangle | Can you take a picture? |

## Never spoken

| Gesture | Why |
|---|---|
| `no_gesture` | A relaxed hand that is not making a sign |
| `middle_finger` | Offensive; recognised but deliberately ignored |
