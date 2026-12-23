// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT

#include "propagon-helper.h"

#include "ns3/double.h"
#include "ns3/mac48-address.h"
#include "ns3/multi-model-spectrum-channel.h"
#include "ns3/node.h"
#include "ns3/pointer.h"
#include "ns3/propagon-channel.h"
#include "ns3/three-gpp-spectrum-propagation-loss-model.h"

#include <cstdlib>

namespace ns3
{

bool
PropagonHelper::IsAvailable()
{
    return std::getenv("PROPAGON_COSIM") != nullptr;
}

NetDeviceContainer
PropagonHelper::Install(NodeContainer phones, Ptr<Node> gateway)
{
    NS_ABORT_MSG_IF(m_network, "There is one network for all phones: call Install once");
    m_network = CreateObject<PropagonNetwork>();
    NetDeviceContainer devices;
    auto add = [&devices](Ptr<Node> node) {
        auto device = CreateObject<VirtualNetDevice>();
        device->SetAddress(Mac48Address::Allocate());
        device->SetNeedsArp(false);
        device->SetIsPointToPoint(false);
        device->SetMtu(1500);
        node->AddDevice(device);
        devices.Add(device);
        return device;
    };
    m_network->SetGateway(add(gateway));
    for (auto it = phones.Begin(); it != phones.End(); ++it)
    {
        m_network->AddPhone(add(*it));
    }
    gateway->AggregateObject(m_network); // it begins and ends with the gateway
    return devices;
}

Ptr<PropagonNetwork>
PropagonHelper::GetNetwork() const
{
    return m_network;
}

Ptr<SpectrumChannel>
PropagonHelper::CreateSpectrumChannel(double frequency)
{
    auto channel = CreateObject<MultiModelSpectrumChannel>();
    auto model = CreateObject<PropagonChannelModel>();
    model->SetAttribute("Frequency", DoubleValue(frequency));
    auto loss = CreateObject<ThreeGppSpectrumPropagationLossModel>();
    loss->SetChannelModel(model);
    channel->AddPhasedArraySpectrumPropagationLossModel(loss);
    // No delay model: 5G-LENA has no timing advance, and a phone that hears
    // the base station late would send while it still receives.
    return channel;
}

} // namespace ns3
