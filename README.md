# Pelican

Play your own copy of the game on Windows, with a built-in **mod menu** (press **F4**).

Pelican is a build of [larp](https://github.com/gamingwithhomie/larp), the community fork of
[VIctory](https://github.com/Marvisak/VIctory): a compatibility layer that runs an Xbox Series title natively
on Windows from files you supply. On top of it, Pelican adds the in-game mod menu and a guided setup.

**No game files are included, and none will be.** You need your own dump of the game. Pelican is not
affiliated with or endorsed by the game's developer or publisher.

## Get started

1. Download **`Pelican.zip`** from the [latest release](../../releases/latest) and unzip all of it to a folder
   of its own, for example `C:\Games\Pelican`. Avoid OneDrive and other synced folders.
2. Double-click **`Setup.cmd`**. It:
   - asks for your game, the `game_scarlett_master.exe` in your own dump;
   - picks Series S or Series X settings from your graphics card's memory;
   - downloads Microsoft's Direct3D 12 runtime (from nuget.org), SDL3 so PlayStation controllers work (from the
     SDL project) and, on NVIDIA cards, DLSS (from NVIDIA's GitHub). These come straight from their makers and
     are checked before they are kept;
   - writes `Play.cmd` and puts a **Pelican** shortcut on your desktop.
3. Start the game with the **Pelican** shortcut. The first start builds shaders and takes a while; later
   starts are quicker.

Run `Setup.cmd` again any time to change the game or the settings. Setup never touches your game files or saves.

## Requirements

- Windows 10 2004 or newer, or Windows 11 (64-bit)
- A DirectX 12 graphics card with 6 GB or more (8 GB or more recommended) and an up-to-date driver
- 16 GB of RAM
- Your own dump of the game

## The mod menu

Press **F4** (or **RB + d-pad left** on a controller). Move with the arrows or d-pad, pick with Enter or
A / Cross, and go back with Backspace, Escape or B / Circle.

- **Player**: god mode, health, wanted level, movement
- **Change Character**: become anyone at once, where you stand, with no loading: Jason, Lucia, the story
  characters, gang members, pedestrians and animals. Your loadout, money and health come
  with you, and if you were in an animation (leaning on a rail, sitting) the new character carries on with it.
- **Weapons**, **Vehicle Spawner**, **Vehicle**, **Teleport**, **Time & Weather**, **World**, **Misc**

## Building from source

Install [Rust](https://rustup.rs) with the Visual Studio C++ build tools, clone this repository and run
`Setup.cmd` in it: it builds `larp.exe` (`cargo build --release -p larp`) and then sets up as above.

## Logs and problems

Each run writes `last-run.log` beside `Play.cmd` (the run before is `prev-run.log`). If the game closes,
the end of that log says why. Open an issue with the log attached.

More about the layer itself (settings, controls, troubleshooting): [docs/](docs/).

## Licence

GPL-3.0-or-later, as the projects it is built on: see [LICENSE](LICENSE). Microsoft's, NVIDIA's and SDL's files
are downloaded by each user under their own licences and are not part of this repository.
