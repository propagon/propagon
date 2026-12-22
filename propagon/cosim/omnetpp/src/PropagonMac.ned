// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT

package propagon;

import inet.common.SimpleModule;

//
// Hands the packets of an interface to ~Propagon and takes what comes back;
// see ~PropagonInterface.
//
simple PropagonMac extends SimpleModule
{
    parameters:
        string interfaceTableModule;
        string propagonModule;
        bool gateway;
        int phone;
        int mtu @unit(B);
        @class(PropagonMac);
        @display("i=block/rxtx");
        @signal[packetReceivedFromUpper](type=inet::Packet);
        @signal[packetSentToLower](type=inet::Packet);
        @signal[packetReceivedFromLower](type=inet::Packet);
        @signal[packetSentToUpper](type=inet::Packet);
        @signal[packetDropped](type=inet::Packet);
        @signal[delay](type=simtime_t);
        @statistic[packetSentToLower](title="packets into the 5G network"; record=count,"sum(packetBytes)","vector(packetBytes)"; interpolationmode=none);
        @statistic[packetReceivedFromLower](title="packets from the 5G network"; record=count,"sum(packetBytes)","vector(packetBytes)"; interpolationmode=none);
        @statistic[packetDropped](title="packets lost or given up in the 5G network"; record=count,"sum(packetBytes)"; interpolationmode=none);
        @statistic[delay](title="time in the 5G network of the packets that arrive here"; unit=s; record=vector,mean,max,histogram; interpolationmode=none);
    gates:
        input upperLayerIn;
        output upperLayerOut;
}
