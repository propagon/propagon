// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT

/**
 * 5G-LENA, the 5G module of ns-3, on a channel of Propagon: a base station
 * sends UDP packets to phones, and every slot goes over the rays between
 * their antenna arrays.
 *
 *   from propagon.cosim import CoSimulation, RayTracedChannel
 *   CoSimulation(RayTracedChannel(scene, fc=3.5e9)).run(["./ns3", "run", "propagon-nr"], echo=True)
 *
 * --model=ThreeGpp takes the TR 38.901 model of ns-3 instead, without Propagon.
 */

#include "ns3/antenna-module.h"
#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/nr-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/propagon-module.h"

#include <iostream>

using namespace ns3;

int
main(int argc, char* argv[])
{
    std::string model = "Propagon";
    double seconds = 0.6;
    double frequency = 3.5e9;
    double bandwidth = 20e6;
    double power = 30.0;
    double distance = 60.0;
    double side = 3.0;
    double speed = 1.0;
    uint32_t phones = 1;
    CommandLine cmd(__FILE__);
    cmd.AddValue("model", "Propagon, or the model of ns-3: ThreeGpp", model);
    cmd.AddValue("seconds", "how long to simulate", seconds);
    cmd.AddValue("frequency", "carrier frequency (Hz)", frequency);
    cmd.AddValue("bandwidth", "Hz", bandwidth);
    cmd.AddValue("power", "of the base station (dBm)", power);
    cmd.AddValue("distance", "of the first phone (m), every further one is 20 m farther away", distance);
    cmd.AddValue("side", "of the phones, off the axis of the base station (m)", side);
    cmd.AddValue("speed", "of the phones (m/s)", speed);
    cmd.AddValue("phones", "number of phones", phones);
    cmd.Parse(argc, argv);

    NodeContainer station(1);
    NodeContainer ues(phones);
    auto still = CreateObject<ConstantPositionMobilityModel>();
    still->SetPosition(Vector(0, 0, 10));
    station.Get(0)->AggregateObject(still);
    for (uint32_t i = 0; i < phones; ++i)
    {
        auto walk = CreateObject<ConstantVelocityMobilityModel>();
        walk->SetPosition(Vector(distance + 20.0 * i, side, 1.5));
        walk->SetVelocity(Vector(speed, 0, 0));
        ues.Get(i)->AggregateObject(walk);
    }

    auto core = CreateObject<NrPointToPointEpcHelper>();
    auto beams = CreateObject<IdealBeamformingHelper>();
    beams->SetAttribute("BeamformingMethod", TypeIdValue(DirectPathBeamforming::GetTypeId()));
    auto nr = CreateObject<NrHelper>();
    nr->SetBeamformingHelper(beams);
    nr->SetEpcHelper(core);

    CcBwpCreator creator;
    auto band = creator.CreateOperationBandContiguousCc({frequency, bandwidth, 1});
    if (model == "Propagon")
    {
        CcBwpCreator::GetAllBwps({band})[0].get()->SetChannel(PropagonHelper::CreateSpectrumChannel(frequency));
    }
    else
    {
        auto channel = CreateObject<NrChannelHelper>();
        channel->ConfigureFactories("UMi", "Default", model);
        channel->AssignChannelsToBands({band});
    }
    const auto parts = CcBwpCreator::GetAllBwps({band});

    nr->SetGnbAntennaAttribute("NumRows", UintegerValue(4));
    nr->SetGnbAntennaAttribute("NumColumns", UintegerValue(4));
    nr->SetGnbAntennaAttribute("AntennaElement", PointerValue(CreateObject<IsotropicAntennaModel>()));
    // One element: DirectPathBeamforming of 5G-LENA v5.3 gives a phone the
    // weights for sending, but ns-3 conjugates those of a receiver since 3.49,
    // and an array would listen to the mirror image of the base station.
    nr->SetUeAntennaAttribute("NumRows", UintegerValue(1));
    nr->SetUeAntennaAttribute("NumColumns", UintegerValue(1));
    nr->SetUeAntennaAttribute("AntennaElement", PointerValue(CreateObject<IsotropicAntennaModel>()));
    nr->SetGnbPhyAttribute("TxPower", DoubleValue(power));
    nr->SetGnbPhyAttribute("Numerology", UintegerValue(1));
    const auto gnbs = nr->InstallGnbDevice(station, parts);
    const auto devices = nr->InstallUeDevice(ues, parts);

    NodeContainer server(1);
    InternetStackHelper internet;
    internet.Install(server);
    internet.Install(ues);
    PointToPointHelper wire;
    wire.SetDeviceAttribute("DataRate", StringValue("10Gbps"));
    wire.SetChannelAttribute("Delay", StringValue("1ms"));
    Ipv4AddressHelper addresses("1.0.0.0", "255.0.0.0");
    const auto link = addresses.Assign(wire.Install(core->GetPgwNode(), server.Get(0)));
    Ipv4StaticRoutingHelper routing;
    routing.GetStaticRouting(server.Get(0)->GetObject<Ipv4>())
        ->AddNetworkRouteTo(Ipv4Address("7.0.0.0"), Ipv4Mask("255.0.0.0"), 1);
    const auto ips = core->AssignUeIpv4Address(devices);
    for (uint32_t i = 0; i < phones; ++i)
    {
        routing.GetStaticRouting(ues.Get(i)->GetObject<Ipv4>())->SetDefaultRoute(core->GetUeDefaultGatewayAddress(), 1);
    }
    nr->AttachToClosestGnb(devices, gnbs);

    ApplicationContainer sinks;
    const double begin = 0.2;
    for (uint32_t i = 0; i < phones; ++i)
    {
        sinks.Add(PacketSinkHelper("ns3::UdpSocketFactory", InetSocketAddress(ips.GetAddress(i), 5000)).Install(ues.Get(i)));
        UdpClientHelper source(ips.GetAddress(i), 5000);
        source.SetAttribute("MaxPackets", UintegerValue(0));
        source.SetAttribute("PacketSize", UintegerValue(1400));
        source.SetAttribute("Interval", TimeValue(MicroSeconds(100 * phones))); // more than the cell can carry
        source.Install(server.Get(0)).Start(Seconds(begin));
    }

    std::vector<double> sum(phones, 0.0);
    std::vector<uint64_t> count(phones, 0);
    for (uint32_t i = 0; i < phones; ++i)
    {
        NrHelper::GetUePhy(devices.Get(i), 0)->TraceConnectWithoutContext(
            "DlDataSinr",
            Callback<void, uint16_t, uint16_t, double, uint16_t>([&sum, &count, i](uint16_t, uint16_t, double sinr, uint16_t) {
                sum[i] += 10 * std::log10(sinr);
                ++count[i];
            }));
    }
    Simulator::Stop(Seconds(seconds));
    Simulator::Run();
    for (uint32_t i = 0; i < phones; ++i)
    {
        std::cout << "phone " << i << " sinr " << (count[i] ? sum[i] / count[i] : NAN) << " dB, "
                  << sinks.Get(i)->GetObject<PacketSink>()->GetTotalRx() * 8e-6 / (seconds - begin) << " Mbit/s\n";
    }
    Simulator::Destroy();
    return 0;
}
