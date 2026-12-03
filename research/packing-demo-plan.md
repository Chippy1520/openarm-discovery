# Packing demo scenarios

**File:** `/home/chip/Desktop/Robotics/openarm-discovery/research/packing-demo-plan.md`

**Status:** plan, then scene layouts. A layout is not a grasp and not a packed order.

## Sources already chosen

The Drive folder `rig-sim` (`1uqLu-ubPFhXgqX2XyRA8RvXFkRpiIE_i`) has README, four sim archive parts, and three setup stills. It has no packing video. Do not treat the school demo mp4s elsewhere in Drive as this task.

Use only the sources already recorded in [demo-shortlist.md](demo-shortlist.md), [packing-video-index.md](packing-video-index.md), and [packing-task-brief.md](packing-task-brief.md). Link only. Do not download or copy a video into the repo.

| Source | Link | What the checked frames support | Licence status |
|---|---|---|---|
| Target POV, Josh Is Packing, 0:36 | https://www.youtube.com/watch?v=rZFT9YlBR0w | Open carton with items at 0:10, cushioning at 0:25, flaps at 0:30. Tape and label were not verified. | Not established. Link only. |
| 3PL order packing, Byrom Lee, 0:28 | https://www.youtube.com/watch?v=wm8YyNIF6zQ | Workstation with cartons, bins, and tape at 0:11. | Not established. Link only. |
| Justine Perales, 22:00 | https://www.youtube.com/watch?v=b9Q2jMwSihg | Hand on closed flaps at 5:40. Not one continuous cycle. | Not established. Link only. |
| FillPak Manual, Ranpak | https://www.youtube.com/watch?v=ci7DbqSRxcs | Hands and paper at a dispenser. Not a robot paper grasp. | Not established. Link only. |
| USPS packing stills | https://www.usps.com/ship/packages.htm | Void fill, tape, and label are separate pictures. | Site images. Link only. |
| Kenney Food Kit meshes | local `pack-assets` | Carton, bottle, bag visuals. | CC0. Already in the private asset folder. |

## Five scenarios

| ID | Task | Start | Order |
|---|---|---|---|
| place_near | Put the object in the box. | Box and cube are both in reach. Cube starts outside. | Cube. |
| two_order | Put two objects in. | Box in reach. Cube and can outside, separated. | Cube, then can. |
| fetch_box | Bring the box in, then pack. | Box is further away. Cube is near. | Grab the box from the near side, bring it close, then the cube. |
| dunnage | Cushion after the item. | One item already in the box. Foam is outside. | Foam. |
| close_filled | Close a filled box. | One item already in. Four flaps open. | Front, back, left, right flaps. No tape. |

## Pass and fail

- Pass for a scene: the script runs, writes `layout.json`, and saves a D455 frame and an overview frame. The D455 frame shows the carton and the staged item.
- Fail: a missing frame, a frame of the empty floor, or a claim that an item was grasped or packed.
- Do not edit `scene.xml`. Add bodies in memory, as `pack/real_scene.py` does.
- Do not download videos.

## Subagents

1. Licence check, no download: `yt-dlp --skip-download --print "%(title)s | %(license)s | %(channel)s"` for the four YouTube links above. Write `/tmp/demo-scenes/licences.txt`. If the tool is missing, write `not established`.
2. Render `one_item` and `brace_place` with `pack/demo_scenes.py`.
3. Render `two_items` and `dunnage`.
4. Render `close_flaps`.

Return the png paths. Do not say a policy can pack the scene.
