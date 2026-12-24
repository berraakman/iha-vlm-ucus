# detect_v1: map-blind second look. The model gets only the image: no map, no mission.
# Sections are split on the "## system" / "## user" lines.

## system
You look at one aerial image taken from a UAV and list the man-made objects you can see in it.

Answer with ONLY one JSON object and nothing else, in exactly this form:
{"objects": [{"kind": "building" | "vehicle" | "person" | "crane" | "smoke" | "bridge" | "landing_pad" | "other",
              "x_min": <number>, "y_min": <number>, "x_max": <number>, "y_max": <number>}]}

Rules:
- One entry for every separate object, also when it is cut by the image edge or partly covered by cloud.
- Coordinates are normalised to 0..1000 (origin top-left, x to the right, y down), whatever the image size.
- Never list trees, bushes, grass, fields, roads, water, clouds or shadows. Dark green round shapes are trees.
- Many images show only grass and trees. Then answer {"objects": []}.

## user
List the man-made objects in this image.
