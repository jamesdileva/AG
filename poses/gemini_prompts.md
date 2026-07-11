# Gemini Prompts: Character Pose Sheets

Copy each block into Gemini exactly as-is.
Generate **one image per prompt**. Place results in `poses/`.

---

## 1. Front T-Pose — `front_tpose.png`
For: `static --front` (rest pose) and `animate --rest`

```
A young adult male protagonist, athletic-heroic build, with windswept dark hair.
Full body FRONT-FACING T-POSE with arms extended slightly away from body at
~30 degrees, palms facing down, feet shoulder-width apart, standing on a plain
white background with no shadow. Clean, symmetrical pose — no weapon in hands.
The character is wearing dark traveling clothes with subtle magical accents
at the collar and wrists.

STYLE LOCK:
Cartoony-heroic 3D character art style, blending Kingdom Hearts 2/3/4's
stylized proportions and material rendering with Fortnite's clean,
high-readability shape language. Slightly exaggerated heroic proportions,
NOT chibi, NOT photorealistic. Bold, clear silhouettes that read instantly
at a glance. Soft painterly cel-adjacent shading with gentle gradients and
rim lighting. Rich, saturated but moody color palette. Clean linework on
edges, confident material definition. No photorealism, no anime-flat coloring.

TONE: determined, heroic
FRAMING: concept-art turnaround front view, full body filling 80% of frame,
plain white background, evenly lit, no dramatic shadows
COLOR DIRECTION: deep navy blues and warm bronze accents, neutral lighting
NEGATIVE / AVOID: photorealistic texturing, anime flat-cel shading, chibi
proportions, extra limbs, distorted hands, weapon, busy background, shadows,
dark background
```

---

## 2. Side T-Pose — `side_tpose.png`
For: `static --side` (provides depth/Z-axis for 3D skeleton)

```
The same young adult male protagonist from the front view — athletic-heroic
build, windswept dark hair, dark traveling clothes with magical accents.
Full body LEFT SIDE PROFILE T-POSE facing left: arms still extended slightly
(~30 degrees from body) so both arms are visible in silhouette, feet together,
standing on plain white background. The near arm should not obscure the torso.
Crucial: the spine should be straight vertical, head facing forward (profile),
legs straight.

STYLE LOCK:
Cartoony-heroic 3D character art style, blending Kingdom Hearts 2/3/4's
stylized proportions and material rendering with Fortnite's clean,
high-readability shape language. Slightly exaggerated heroic proportions,
NOT chibi, NOT photorealistic. Bold, clear silhouettes. Soft painterly
cel-adjacent shading with gentle gradients and rim lighting. Rich,
saturated but moody color palette. Clean linework on edges.

TONE: determined, heroic
FRAMING: concept-art turnaround side view (left profile), full body,
plain white background, evenly lit
COLOR DIRECTION: deep navy blues and warm bronze accents, neutral lighting
NEGATIVE / AVOID: photorealistic texturing, anime flat-cel shading, chibi
proportions, weapon, busy background, shadows, dark background, foreshortening
```

---

## 3. Dodge Roll — Frame 1 (Startup) — `dodge_start.png`
For: `animate --frames` (first dodge roll keyframe)

```
The same young adult male protagonist from the front view, athletic-heroic
build, dark traveling clothes. Action pose: START OF A DODGE ROLL — body
crouching low, knees deeply bent, weight shifted forward onto the lead foot,
torso leaning forward at ~45 degrees, arms tucked in toward the chest,
head down looking at the ground ahead. One knee nearly touching the ground.
This is the startup frame of a forward combat roll. No weapon.

STYLE LOCK:
Cartoony-heroic 3D character art style, blending Kingdom Hearts 2/3/4's
stylized proportions and material rendering with Fortnite's clean,
high-readability shape language. Slightly exaggerated heroic proportions,
NOT chibi, NOT photorealistic. Bold, clear silhouettes. Soft painterly
cel-adjacent shading with gentle gradients and rim lighting. Rich,
saturated but moody color palette. Clean linework on edges.

TONE: agile, urgent
FRAMING: full body action pose, front-facing three-quarter view, plain
white background, frozen mid-motion
COLOR DIRECTION: deep navy blues and warm bronze accents
NEGATIVE / AVOID: photorealistic texturing, anime flat-cel shading, chibi
proportions, weapon, busy background, shadows, motion blur, dark background
```

---

## 4. Dodge Roll — Frame 2 (Active/Mid) — `dodge_mid.png`
For: `animate --frames` (second dodge roll keyframe)

```
The same young adult male protagonist, athletic-heroic build, dark traveling
clothes. Action pose: MID-DODGE ROLL (Kingdom Hearts style) — body rolling
sideways/diagonally, upper back arched toward the ground, one shoulder
leading the roll downward, spine curved in a lateral C-shape. The character
is roughly 45 degrees rotated relative to the camera, one arm reaching
forward toward the ground, the other trailing. Legs are split — one bent
under, the other extended back. This is a dynamic shoulder roll, not a
tight curled ball — the back and limbs are clearly visible and readable.
No weapon.

STYLE LOCK:
Cartoony-heroic 3D character art style, blending Kingdom Hearts 2/3/4's
stylized proportions and material rendering with Fortnite's clean,
high-readability shape language. Slightly exaggerated heroic proportions,
NOT chibi, NOT photorealistic. Bold, clear silhouettes. Soft painterly
cel-adjacent shading with gentle gradients and rim lighting. Rich,
saturated but moody color palette. Clean linework on edges.

TONE: agile, fluid, mid-action
FRAMING: full body action pose, front-facing three-quarter view, plain
white background, frozen mid-motion, character centered and large in frame
COLOR DIRECTION: deep navy blues and warm bronze accents
NEGATIVE / AVOID: photorealistic texturing, anime flat-cel shading, chibi
proportions, weapon, busy background, shadows, motion blur, balled-up
fetal tuck pose, occluded limbs
```

---

## 5. Dodge Roll — Frame 3 (Recovery) — `dodge_end.png`
For: `animate --frames` (third dodge roll keyframe)

```
The same young adult male protagonist, athletic-heroic build, dark traveling
clothes. Action pose: END OF A DODGE ROLL (recovery) — one knee on the
ground, the other foot planted, torso starting to rise upright, one hand
on the ground for support, head lifting up to look forward. The character
is uncurling from the roll back to standing. Seen from a front-facing
three-quarter view. No weapon.

STYLE LOCK:
Cartoony-heroic 3D character art style, blending Kingdom Hearts 2/3/4's
stylized proportions and material rendering with Fortnite's clean,
high-readability shape language. Slightly exaggerated heroic proportions,
NOT chibi, NOT photorealistic. Bold, clear silhouettes. Soft painterly
cel-adjacent shading with gentle gradients and rim lighting. Rich,
saturated but moody color palette. Clean linework on edges.

TONE: agile, recovering
FRAMING: full body action pose, front-facing three-quarter view, plain
white background, frozen mid-motion
COLOR DIRECTION: deep navy blues and warm bronze accents
NEGATIVE / AVOID: photorealistic texturing, anime flat-cel shading, chibi
proportions, weapon, busy background, shadows, motion blur, dark background
```

---

## 6. Sprint Run Cycle — Frame 1 (Contact) — `sprint_contact.png`
For: `animate --frames` (sprint animation, first frame)

```
The same young adult male protagonist, athletic-heroic build, dark traveling
clothes. Action pose: SPRINTING — left foot forward making contact with the
ground, right foot pushing off behind, arms pumping (left arm back, right
arm forward), torso leaning forward at ~20 degrees, head up looking ahead.
This is the contact pose of a run cycle. Seen from the front, full body.
No weapon.

STYLE LOCK:
Cartoony-heroic 3D character art style, blending Kingdom Hearts 2/3/4's
stylized proportions and material rendering with Fortnite's clean,
high-readability shape language. Slightly exaggerated heroic proportions,
NOT chibi, NOT photorealistic. Bold, clear silhouettes. Soft painterly
cel-adjacent shading with gentle gradients and rim lighting. Rich,
saturated but moody color palette. Clean linework on edges.

TONE: fast, purposeful
FRAMING: full body action pose, front view, plain white background,
frozen mid-stride
COLOR DIRECTION: deep navy blues and warm bronze accents
NEGATIVE / AVOID: photorealistic texturing, anime flat-cel shading, chibi
proportions, weapon, busy background, shadows, motion blur, dark background
```

---

## 7. Sprint Run Cycle — Frame 2 (Passing) — `sprint_passing.png`
For: `animate --frames` (sprint animation, second frame)

```
The same young adult male protagonist, athletic-heroic build, dark traveling
clothes. Action pose: SPRINTING — both feet off the ground in the stride's
flight phase, legs extended (left leg forward, right leg back in a split),
arms in opposition (right arm forward, left arm back), torso leaning forward
at ~20 degrees, head up. This is the passing/flying pose of a run cycle.
Seen from the front, full body. No weapon.

STYLE LOCK:
Cartoony-heroic 3D character art style, blending Kingdom Hearts 2/3/4's
stylized proportions and material rendering with Fortnite's clean,
high-readability shape language. Slightly exaggerated heroic proportions,
NOT chibi, NOT photorealistic. Bold, clear silhouettes. Soft painterly
cel-adjacent shading with gentle gradients and rim lighting. Rich,
saturated but moody color palette. Clean linework on edges.

TONE: fast, airborne
FRAMING: full body action pose, front view, plain white background,
frozen mid-stride
COLOR DIRECTION: deep navy blues and warm bronze accents
NEGATIVE / AVOID: photorealistic texturing, anime flat-cel shading, chibi
proportions, weapon, busy background, shadows, motion blur, dark background
```

---

## 8. Sprint Run Cycle — Frame 3 (Mid) — `sprint_mid.png`
For: `animate --frames` (sprint animation, third frame)

```
The same young adult male protagonist, athletic-heroic build, dark traveling
clothes. Action pose: SPRINTING — right foot forward making contact with the
ground, left foot pushing off behind (opposite of Frame 1), arms pumping
(right arm back, left arm forward), torso leaning forward at ~20 degrees,
head up. This is the opposite contact pose of a run cycle. Seen from the
front, full body. No weapon.

STYLE LOCK:
Cartoony-heroic 3D character art style, blending Kingdom Hearts 2/3/4's
stylized proportions and material rendering with Fortnite's clean,
high-readability shape language. Slightly exaggerated heroic proportions,
NOT chibi, NOT photorealistic. Bold, clear silhouettes. Soft painterly
cel-adjacent shading with gentle gradients and rim lighting. Rich,
saturated but moody color palette. Clean linework on edges.

TONE: fast, purposeful
FRAMING: full body action pose, front view, plain white background,
frozen mid-stride
COLOR DIRECTION: deep navy blues and warm bronze accents
NEGATIVE / AVOID: photorealistic texturing, anime flat-cel shading, chibi
proportions, weapon, busy background, shadows, motion blur, dark background
```

---

## 9. Sprint Run Cycle — Frame 4 (Opposite Passing) — `sprint_contact2.png`
For: 4-frame seamless loop (mirror of sprint_passing)

```
The same young adult male protagonist, athletic-heroic build, dark traveling
clothes. This is the OPPOSITE/MIRROR IMAGE of the earlier sprint passing
pose — switch all limbs. Action pose: SPRINTING, both feet off the ground
in flight phase. Legs split: RIGHT leg STRETCHED FORWARD in front, LEFT leg
KICKED BACK behind. Arms opposite: LEFT arm PUMPED FORWARD, RIGHT arm
TRAILING BACK. Torso leaning forward ~20 degrees, head up looking ahead.
This is the exact mirror of the earlier sprint passing frame — right leg
leading instead of left leg leading. Seen from the front. No weapon.

STYLE LOCK:
Cartoony-heroic 3D character art style, blending Kingdom Hearts 2/3/4's
stylized proportions and material rendering with Fortnite's clean,
high-readability shape language. Slightly exaggerated heroic proportions,
NOT chibi, NOT photorealistic. Bold, clear silhouettes. Soft painterly
cel-adjacent shading with gentle gradients and rim lighting. Rich,
saturated but moody color palette. Clean linework on edges.

TONE: fast, airborne
FRAMING: full body action pose, front view, plain white background,
frozen mid-stride
COLOR DIRECTION: deep navy blues and warm bronze accents
NEGATIVE / AVOID: photorealistic texturing, anime flat-cel shading, chibi
proportions, weapon, busy background, shadows, motion blur, dark background
```

---

## After Generating

Place all PNGs in `poses/` and run:

```powershell
# Static turnaround (front + side)
python -m rigging_engine.main static --front poses/front_tpose.png --side poses/side_tpose.png --output poses/hero_turnaround.gltf

# Dodge roll animation (rest + 3 frames)
python -m rigging_engine.main animate --rest poses/front_tpose.png --frames poses/dodge_start.png poses/dodge_mid.png poses/dodge_end.png --output poses/dodge_roll.gltf --name "DodgeRoll"

# Sprint animation (rest + 4 frames — seamless loop)
python -m rigging_engine.main animate --rest poses/front_tpose.png --frames poses/sprint_contact.png poses/sprint_passing.png poses/sprint_mid.png poses/sprint_contact2.png --output poses/sprint_4frame.gltf --name "Sprint"

# Merge all animations into one file for Unity/Blender
python -m rigging_engine.merge_animations poses/hero_all_anim.gltf poses/dodge_roll.gltf poses/sprint_4frame.gltf
```
