// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT

/**
 * A phone walks past a base station, and ns-3 asks Propagon for the channel
 * on the way: the path gain and the delay as every device of ns-3 can use
 * them, and what antenna arrays receive. Start it with Propagon:
 *
 *   from propagon.cosim import CoSimulation, StatisticalChannel
 *   CoSimulation(StatisticalChannel("UMi", fc=3.5e9)).run(["./ns3", "run", "propagon-channel"], echo=True)
 */

#include "ns3/antenna-module.h"
#include "ns3/core-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/propagon-module.h"
#include "ns3/spectrum-module.h"

#include <iomanip>
#include <iostream>

using namespace ns3;

int
main(int argc, char* argv[])
{
    double seconds = 5.0;
    double speed = 1.5;
    double interval = 0.5;
    double frequency = 0;
    uint32_t bands = 11;
    bool dual = false;
    CommandLine cmd(__FILE__);
    cmd.AddValue("seconds", "how long the phone walks (s)", seconds);
    cmd.AddValue("speed", "how fast (m/s)", speed);
    cmd.AddValue("interval", "between two looks at the channel (s)", interval);
    cmd.AddValue("frequency", "carrier frequency (Hz), 0: that of Propagon", frequency);
    cmd.AddValue("bands", "number of bands of 10 MHz", bands);
    cmd.AddValue("dual", "antenna elements with two polarizations", dual);
    cmd.Parse(argc, argv);

    NodeContainer nodes(2);
    auto still = CreateObject<ConstantPositionMobilityModel>();
    still->SetPosition(Vector(0, 0, 10));
    nodes.Get(0)->AggregateObject(still);
    auto walk = CreateObject<ConstantVelocityMobilityModel>();
    walk->SetPosition(Vector(30, 5, 1.5));
    walk->SetVelocity(Vector(speed, 0.4 * speed, 0));
    nodes.Get(1)->AggregateObject(walk);

    auto loss = CreateObjectWithAttributes<PropagonPropagationLossModel>("Frequency", DoubleValue(frequency));
    auto delay = CreateObject<PropagonPropagationDelayModel>();
    auto wideband = CreateObjectWithAttributes<PropagonSpectrumPropagationLossModel>("Frequency", DoubleValue(frequency));

    auto matrices = CreateObjectWithAttributes<PropagonChannelModel>("Frequency", DoubleValue(frequency),
                                                                     "UpdatePeriod", TimeValue(Time(0)));
    auto arrays = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    arrays->SetChannelModel(matrices);
    auto array = [dual](uint32_t rows, uint32_t columns, double bearing, double downtilt, Ptr<AntennaModel> element) {
        return CreateObjectWithAttributes<UniformPlanarArray>("NumRows", UintegerValue(rows),
                                                              "NumColumns", UintegerValue(columns),
                                                              "BearingAngle", DoubleValue(bearing),
                                                              "DowntiltAngle", DoubleValue(downtilt),
                                                              "PolSlantAngle", DoubleValue(dual ? M_PI / 4 : 0),
                                                              "IsDualPolarized", BooleanValue(dual),
                                                              "AntennaElement", PointerValue(element));
    };
    auto station = array(2, 4, 0.2, 0.1, CreateObject<ThreeGppAntennaModel>());
    auto phone = array(1, 2, 2.0, 0.0, CreateObject<IsotropicAntennaModel>());
    // ns-3 conjugates the weights of the receiver (w^H H v), so the one that
    // transmits points at the other with the conjugate of its vector.
    auto beam = station->GetBeamformingVector(Angles(walk->GetPosition(), still->GetPosition()));
    for (size_t i = 0; i < beam.GetSize(); ++i)
    {
        beam[i] = std::conj(beam[i]);
    }
    station->SetBeamformingVector(beam);
    phone->SetBeamformingVector(phone->GetBeamformingVector(Angles(still->GetPosition(), walk->GetPosition())));

    const double fc = frequency > 0 ? frequency : PropagonPartner::Get().Client().fc;
    std::vector<double> centers;
    for (uint32_t i = 0; i < bands; ++i)
    {
        centers.push_back(fc + 10e6 * (i - (bands - 1) / 2.0));
    }
    auto model = Create<SpectrumModel>(centers);
    auto signal = Create<SpectrumSignalParameters>();
    signal->psd = Create<SpectrumValue>(model);
    *signal->psd = 1.0;

    std::cout << std::setprecision(17);
    for (double t = 0; t <= seconds + 1e-9; t += interval)
    {
        Simulator::Schedule(Seconds(t), [&] {
            const auto at = walk->GetPosition();
            std::cout << "time " << Simulator::Now().GetSeconds() << " at " << at.x << " " << at.y << " " << at.z
                      << " gain " << loss->CalcRxPower(0, still, walk) << " back " << loss->CalcRxPower(0, walk, still)
                      << " delay " << delay->GetDelay(still, walk).GetSeconds() << std::endl;
            std::cout << "wideband";
            const auto received = wideband->CalcRxPowerSpectralDensity(signal, still, walk);
            for (auto v = received->ConstValuesBegin(); v != received->ConstValuesEnd(); ++v)
            {
                std::cout << " " << *v;
            }
            std::cout << std::endl << "arrays";
            const auto beamed = arrays->CalcRxPowerSpectralDensity(signal,
                                                                    still,
                                                                    walk,
                                                                    station,
                                                                    phone,
                                                                    station->GetBeamformingVectorRef(),
                                                                    phone->GetBeamformingVectorRef());
            for (auto v = beamed->psd->ConstValuesBegin(); v != beamed->psd->ConstValuesEnd(); ++v)
            {
                std::cout << " " << *v;
            }
            std::cout << std::endl << "arrays-back";
            const auto back = arrays->CalcRxPowerSpectralDensity(signal,
                                                                  walk,
                                                                  still,
                                                                  phone,
                                                                  station,
                                                                  phone->GetBeamformingVectorRef(),
                                                                  station->GetBeamformingVectorRef());
            for (auto v = back->psd->ConstValuesBegin(); v != back->psd->ConstValuesEnd(); ++v)
            {
                std::cout << " " << *v;
            }
            std::cout << std::endl;
        });
    }
    std::cout << "beam-station";
    for (size_t i = 0; i < station->GetNumElems(); ++i)
    {
        const auto w = station->GetBeamformingVectorRef()[i];
        std::cout << " " << w.real() << " " << w.imag();
    }
    std::cout << std::endl << "beam-phone";
    for (size_t i = 0; i < phone->GetNumElems(); ++i)
    {
        const auto w = phone->GetBeamformingVectorRef()[i];
        std::cout << " " << w.real() << " " << w.imag();
    }
    std::cout << std::endl;
    Simulator::Run();
    Simulator::Destroy();
    return 0;
}
