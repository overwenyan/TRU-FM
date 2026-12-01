# Read-only SMB mounts on lambda-scalar

Verified on December 1, 2026.

Use the existing rclone remote `vfib_server`. Its configuration already
contains the SMB credentials, so mounting does not prompt for the SMB
password. FUSE lets your Linux user mount the shares without sudo. If the
SMB password changes, update the saved credentials in rclone.

Run each command in a separate terminal or tmux pane:

```bash
rclone mount vfib_server:ritmo_read "$HOME/RITMO" --read-only
rclone mount vfib_server:vfib_read "$HOME/VTStudy" --read-only
rclone mount vfib_server:vscut "$HOME/VScutTRU" --read-only
```

Check which paths are already mounted before starting a new process:

```bash
findmnt -t fuse.rclone -o TARGET,FSTYPE,VFS-OPTIONS
```

The mounts depend on their foreground rclone processes and need to be
started again after a reboot. In the original session, daemon mode left
disconnected mounts. If a mount reports “Transport endpoint is not
connected,” unmount that specific path with
`fusermount3 -u "$HOME/RITMO"` (substitute the affected path) and restart
its foreground command.

Verification covered a sample file read on each share and a read of the
RITMO Phase 2 `database tables/LSI.csv` file.
