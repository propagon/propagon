// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT

/**
 * Wi-Fi of ns-3 on a channel of Propagon: a phone walks away from an access
 * point and answers its packets. Prints time, position of the phone and
 * received level (dBm) of every packet that begins to arrive there.
 *
 *   from propagon.cosim import CoSimulation, RayTracedChannel
 *   CoSimulation(RayTracedChannel(scene, fc=2.412e9)).run(["./ns3", "run", "propagon-wifi"], echo=True)
 */

#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/propagon-module.h"
#include "ns3/wifi-module.h"

#include <cmath>
#include <iomanip>
#include <iostream>

using namespace ns3;

int
main(int argc, char* argv[])
{
    double seconds = 5.0;
    double speed = 10.0;
    CommandLine cmd(__FILE__);
    cmd.AddValue("seconds", "how long to simulate", seconds);
    cmd.AddValue("speed", "of the phone, along the x axis (m/s)", speed);
    cmd.Parse(argc, argv);

    NodeContainer nodes(2);
    auto still = CreateObject<ConstantPositionMobilityModel>();
    still->SetPosition(Vector(0, 0, 10));
    nodes.Get(0)->AggregateObject(still);
    auto walk = CreateObject<ConstantVelocityMobilityModel>();
    walk->SetPosition(Vector(20, 0, 1.5));
    walk->SetVelocity(Vector(speed, 0, 0));
    nodes.Get(1)->AggregateObject(walk);

    YansWifiChannelHelper channel;
    channel.SetPropagationDelay("ns3::PropagonPropagationDelayModel");
    channel.AddPropagationLoss("ns3::PropagonPropagationLossModel");
    YansWifiPhyHelper phy;
    phy.SetChannel(channel.Create());
    phy.Set("ChannelSettings", StringValue("{1, 20, BAND_2_4GHZ, 0}"));
    phy.Set("TxPowerStart", DoubleValue(20.0));
    phy.Set("TxPowerEnd", DoubleValue(20.0));
    WifiHelper wifi;
    wifi.SetStandard(WIFI_STANDARD_80211g);
    wifi.SetRemoteStationManager("ns3::ConstantRateWifiManager", "DataMode", StringValue("ErpOfdmRate24Mbps"));
    WifiMacHelper mac;
    mac.SetType("ns3::AdhocWifiMac");
    const auto devices = wifi.Install(phy, mac, nodes);

    InternetStackHelper().Install(nodes);
    Ipv4AddressHelper addresses("10.0.0.0", "255.255.255.0");
    const auto ip = addresses.Assign(devices);
    UdpEchoServerHelper(7).Install(nodes.Get(1));
    UdpEchoClientHelper client(ip.GetAddress(1), 7);
    client.SetAttribute("MaxPackets", UintegerValue(1000000));
    client.SetAttribute("Interval", TimeValue(MilliSeconds(100)));
    client.Install(nodes.Get(0)).Start(MilliSeconds(100));

    DynamicCast<WifiNetDevice>(devices.Get(1))
        ->GetPhy()
        ->TraceConnectWithoutContext("PhyRxBegin",
                                     Callback<void, Ptr<const Packet>, RxPowerWattPerChannelBand>(
                                         [&walk](Ptr<const Packet>, RxPowerWattPerChannelBand power) {
                                             const auto at = walk->GetPosition();
                                             std::cout << std::setprecision(12) << Simulator::Now().GetSeconds() << " "
                                                       << at.x << " " << at.y << " " << at.z << " "
                                                       << 10 * std::log10(1e3 * power.begin()->second) << "\n";
                                         }));
    Simulator::Stop(Seconds(seconds));
    Simulator::Run();
    Simulator::Destroy();
    return 0;
}
