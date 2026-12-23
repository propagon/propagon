// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT

package propagon;

import inet.common.SimpleModule;

//
// The connection to Propagon, which runs at the same time, and the 5G network
// that Propagon simulates. A network has one of them, called `propagon`:
// ~PropagonPathLoss and ~PropagonPropagation take the channels of Propagon
// from it, and the ~PropagonInterface modules of the phones and of the
// gateway give it their packets.
//
// Start the simulation with propagon.cosim.CoSimulation.run in Python, which
// says in the environment variable PROPAGON_COSIM where Propagon listens.
//
// This simulation leads: Propagon follows to the time at which something can
// come out of its network, so packets arrive exactly when they would in
// Propagon alone.
//
simple Propagon extends SimpleModule
{
    parameters:
        object flows = default({}); // for the packets of a UDP or TCP port the name of their flow in Propagon, such as {"5060": "voice"}; all others take the first flow
        string packetLog = default(""); // write every packet that enters (S) or leaves (A) the network to this file
        @class(Propagon);
        @display("i=block/network2");
}
