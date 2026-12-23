// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT

/**
 * Phones use the internet of ns-3 through the 5G network of Propagon:
 *
 *   server ---- 1 Gbit/s, 10 ms ---- gateway ~~~~ Propagon ~~~~ phones
 *
 * Every phone downloads with TCP, or it receives and answers UDP packets.
 *
 *   from propagon.cosim import CoSimulation
 *   from propagon.stack import ProtocolBench
 *   CoSimulation(network=ProtocolBench(n_users=2, duration=2.0)).run(
 *       ["./ns3", "run", "propagon-phones --phones=2 --seconds=2"], echo=True)
 */

#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/propagon-module.h"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>

using namespace ns3;

int
main(int argc, char* argv[])
{
    uint32_t phones = 1;
    double seconds = 1.0;
    double speed = 0.0;
    bool tcp = true;
    std::string record;
    std::string flow;
    CommandLine cmd(__FILE__);
    cmd.AddValue("phones", "number of phones, the same as in Propagon", phones);
    cmd.AddValue("seconds", "how long to simulate", seconds);
    cmd.AddValue("speed", "of the phones (m/s), when Propagon asks where they are", speed);
    cmd.AddValue("tcp", "downloads with TCP, or UDP packets that the phones send back", tcp);
    cmd.AddValue("record", "write every packet that enters or leaves the 5G network to this file", record);
    cmd.AddValue("flow", "name of the flow in Propagon for the packets of the application", flow);
    cmd.Parse(argc, argv);

    // a phone and a server of today; ns-3 begins with 536 bytes and 128 kB
    Config::SetDefault("ns3::TcpSocket::SegmentSize", UintegerValue(1448));
    Config::SetDefault("ns3::TcpSocket::SndBufSize", UintegerValue(8 << 20));
    Config::SetDefault("ns3::TcpSocket::RcvBufSize", UintegerValue(8 << 20));

    NodeContainer server(1);
    NodeContainer gateway(1);
    NodeContainer ues(phones);
    InternetStackHelper().InstallAll();

    PointToPointHelper wire;
    wire.SetDeviceAttribute("DataRate", StringValue("1Gbps"));
    wire.SetChannelAttribute("Delay", StringValue("10ms"));
    Ipv4AddressHelper addresses("192.0.2.0", "255.255.255.0");
    const auto far = addresses.Assign(wire.Install(server.Get(0), gateway.Get(0)));

    PropagonHelper propagon;
    const auto devices = propagon.Install(ues, gateway.Get(0));
    addresses.SetBase("10.0.0.0", "255.255.0.0");
    const auto near = addresses.Assign(devices); // the gateway first, then the phones

    Ipv4StaticRoutingHelper routing;
    routing.GetStaticRouting(server.Get(0)->GetObject<Ipv4>())->SetDefaultRoute(far.GetAddress(1), 1);
    for (uint32_t i = 0; i < phones; ++i)
    {
        routing.GetStaticRouting(ues.Get(i)->GetObject<Ipv4>())->SetDefaultRoute(near.GetAddress(0), 1);
        auto walk = CreateObject<ConstantVelocityMobilityModel>();
        walk->SetPosition(Vector(60.0 + 40.0 * i, 20.0, 1.5));
        walk->SetVelocity(Vector(speed, 0, 0));
        ues.Get(i)->AggregateObject(walk);
    }

    const uint16_t port = 5000;
    ApplicationContainer sinks;
    for (uint32_t i = 0; i < phones; ++i)
    {
        const InetSocketAddress phone(near.GetAddress(1 + i), port);
        if (tcp)
        {
            sinks.Add(PacketSinkHelper("ns3::TcpSocketFactory", phone).Install(ues.Get(i)));
            BulkSendHelper source("ns3::TcpSocketFactory", phone);
            source.Install(server.Get(0)).Start(MilliSeconds(10));
        }
        else
        {
            UdpEchoServerHelper(port).Install(ues.Get(i));
            UdpEchoClientHelper client(near.GetAddress(1 + i), port);
            client.SetAttribute("MaxPackets", UintegerValue(1000000));
            client.SetAttribute("Interval", TimeValue(MilliSeconds(7)));
            client.SetAttribute("PacketSize", UintegerValue(300));
            client.Install(server.Get(0)).Start(MilliSeconds(10 + i));
        }
    }
    const auto network = propagon.GetNetwork();
    if (!flow.empty())
    {
        network->AssignPort(port, flow);
    }

    std::ofstream log;
    uint64_t arrived[2]{0, 0};
    Time waited[2];
    if (!record.empty())
    {
        log.open(record);
    }
    network->TraceConnectWithoutContext(
        "Sent", Callback<void, uint32_t, bool, Ptr<const Packet>, Time>([&](uint32_t u, bool ul, Ptr<const Packet> p, Time) {
            if (log.is_open())
            {
                std::vector<uint8_t> bytes(p->GetSize());
                p->CopyData(bytes.data(), bytes.size());
                log << "S " << Simulator::Now().GetNanoSeconds() << " " << u << " " << ul << " " << std::hex;
                for (const auto b : bytes)
                {
                    log << std::setw(2) << std::setfill('0') << static_cast<int>(b);
                }
                log << std::dec << "\n";
            }
        }));
    network->TraceConnectWithoutContext(
        "Arrived", Callback<void, uint32_t, bool, Ptr<const Packet>, Time>([&](uint32_t u, bool ul, Ptr<const Packet> p, Time d) {
            ++arrived[ul];
            waited[ul] += d;
            if (log.is_open())
            {
                log << "A " << Simulator::Now().GetNanoSeconds() << " " << u << " " << ul << " " << p->GetSize() << " "
                    << d.GetNanoSeconds() << "\n";
            }
        }));

    Simulator::Stop(Seconds(seconds));
    Simulator::Run();
    for (const bool ul : {false, true})
    {
        std::cout << (ul ? "uplink  " : "downlink") << " " << arrived[ul] << " packets, "
                  << (arrived[ul] ? waited[ul].GetSeconds() * 1e3 / arrived[ul] : 0) << " ms in the 5G network\n";
    }
    for (uint32_t i = 0; i < sinks.GetN(); ++i)
    {
        std::cout << "phone " << i << " received " << sinks.Get(i)->GetObject<PacketSink>()->GetTotalRx() * 8e-6 / seconds
                  << " Mbit/s\n";
    }
    const auto states = network->GetState();
    for (uint32_t i = 0; i < states.size(); ++i)
    {
        std::cout << "phone " << i << " is in cell " << states[i].cell;
        if (!std::isnan(states[i].rsrp)) // a cell without a radio channel knows no level
        {
            std::cout << ", " << states[i].rsrp << " dBm, " << states[i].sinr << " dB";
        }
        std::cout << "\n";
    }
    Simulator::Destroy();
    return 0;
}
