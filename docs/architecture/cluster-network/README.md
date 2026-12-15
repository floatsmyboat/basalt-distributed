# Persist direct-link interrupt moderation

The ConnectX-4 Lx profile sets fixed receive and transmit interrupt moderation to 4 microseconds or 8 frames. Apply it to the dedicated expert-cluster interface on each host. Keep a separate management connection available when testing network profile changes.

## Netplan with NetworkManager

Replace `cluster-uplink` in [netplan-networkmanager.yaml](netplan-networkmanager.yaml) with the existing Netplan Ethernet definition ID for the cluster port and `CLUSTER_INTERFACE` with its Linux device name. Identify the active profile and its generated file with `nmcli -f NAME,DEVICE,FILENAME connection show --active`. The explicit interface name pins the profile to the intended port alongside any existing MAC match. Install the resulting file as `/etc/netplan/90-basalt-cluster-coalesce.yaml` with mode 0600. Netplan merges the fields into the existing profile and generates the NetworkManager keyfile at boot. [Netplan passthrough documentation](https://netplan.readthedocs.io/en/stable/netplan-everywhere/)

## Netplan with systemd-networkd

Use `networkctl status DEVICE` to find the current Link File for the cluster port. If it is named `CLUSTER.link`, install [systemd-link.conf](systemd-link.conf) as `/etc/systemd/network/CLUSTER.link.d/60-basalt-coalesce.conf`. The drop-in is loaded with the existing link file when udev configures the NIC. [systemd.link documentation](https://www.freedesktop.org/software/systemd/man/latest/systemd.link.html)

## Verify

After device initialization, `ethtool -c DEVICE` should show adaptive RX and TX off, both usec values at 4, and both frame values at 8. Use the dedicated link for the latency and throughput checks. The synthetic benchmark uses a 20 KiB TCP request and 80 KiB reply for the decode-sized round trip. Check tail latency with and without a gap between requests before applying this profile to other hardware.

Remove the installed overlay or drop-in to return to the host's original boot configuration.
