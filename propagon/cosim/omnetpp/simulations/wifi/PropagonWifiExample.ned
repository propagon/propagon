// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT

package propagon.simulations.wifi;

import inet.networklayer.configurator.ipv4.Ipv4NetworkConfigurator;
import inet.node.contract.INetworkNode;
import inet.physicallayer.wireless.common.contract.packetlevel.IRadioMedium;
import propagon.Propagon;

//
// Wi-Fi between a fixed station and a phone that walks away from it, over
// the channel of Propagon.
//
network PropagonWifiExample
{
    parameters:
        @display("bgb=300,100");
    submodules:
        propagon: Propagon {
            @display("p=40,15");
        }
        configurator: Ipv4NetworkConfigurator {
            @display("p=100,15");
        }
        radioMedium: <default("Ieee80211ScalarRadioMedium")> like IRadioMedium {
            @display("p=160,15");
        }
        station: <default("AdhocHost")> like INetworkNode {
            @display("i=device/accesspoint");
        }
        phone: <default("AdhocHost")> like INetworkNode {
            @display("i=device/cellphone");
        }
}
