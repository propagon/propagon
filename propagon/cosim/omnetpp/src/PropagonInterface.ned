// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT

package propagon;

import inet.linklayer.contract.IWirelessInterface;
import inet.networklayer.common.NetworkInterface;

//
// A network interface of a phone, or of the gateway where the internet
// begins, whose IPv4 packets cross the 5G network of ~Propagon.
//
// The phones here are the phones of the network in Propagon, in the order in
// which they stand in the simulation, unless `phone` gives their numbers.
//
module PropagonInterface extends NetworkInterface like IWirelessInterface
{
    parameters:
        string interfaceTableModule;
        string propagonModule = default("propagon"); // path of the ~Propagon module
        bool gateway = default(false); // the one interface between the 5G network and the internet
        int phone = default(-1); // number of the phone in Propagon, from 0; -1: the next one
        int mtu @unit(B) = default(1500B);
        *.interfaceTableModule = default(absPath(this.interfaceTableModule));
        *.propagonModule = this.propagonModule;
        *.gateway = this.gateway;
        *.phone = this.phone;
        *.mtu = this.mtu;
        @display("i=block/ifcard");
    gates:
        input upperLayerIn;
        output upperLayerOut;
        input radioIn @labels(IWirelessSignal); // stays without a use: the radio is that of Propagon
    submodules:
        mac: PropagonMac {
            @display("p=300,100");
        }
    connections allowunconnected:
        upperLayerIn --> { @display("m=n"); } --> mac.upperLayerIn;
        mac.upperLayerOut --> { @display("m=n"); } --> upperLayerOut;
}
