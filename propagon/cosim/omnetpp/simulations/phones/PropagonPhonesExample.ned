// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT

package propagon.simulations.phones;

import inet.networklayer.configurator.ipv4.Ipv4NetworkConfigurator;
import inet.node.inet.Router;
import inet.node.inet.StandardHost;
import ned.DatarateChannel;
import propagon.Propagon;

//
// A server on the internet, 10 ms away from the gateway of a 5G network, and
// the phones in that network, which Propagon simulates.
//
network PropagonPhonesExample
{
    parameters:
        int phones = default(1); // the same number as in Propagon
        @display("bgb=700,400");
    submodules:
        propagon: Propagon {
            @display("p=100,60");
        }
        configurator: Ipv4NetworkConfigurator {
            @display("p=250,60");
        }
        server: StandardHost {
            @display("p=100,220;i=device/server");
        }
        gateway: Router {
            @display("p=300,220");
        }
        phone[phones]: StandardHost {
            @display("p=550,120,c,80;i=device/cellphone");
        }
    connections:
        server.pppg++ <--> DatarateChannel { delay = 10ms; datarate = 1Gbps; } <--> gateway.pppg++;
}
