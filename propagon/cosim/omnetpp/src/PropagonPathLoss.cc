// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT

#include "PropagonPathLoss.h"

#include "inet/common/ModuleAccess.h"
#include "inet/physicallayer/wireless/common/contract/packetlevel/INarrowbandSignalAnalogModel.h"
#include "inet/physicallayer/wireless/common/contract/packetlevel/IRadio.h"
#include "inet/physicallayer/wireless/common/contract/packetlevel/IReceptionPathLoss.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <utility>
#include <vector>

namespace propagon
{

using namespace inet;
using namespace inet::physicallayer;

Define_Module(PropagonPathLoss);

namespace
{

/// The sum of the rays at a frequency, for vertical polarization at both ends.
class RayLoss : public IReceptionPathLoss
{
  public:
    RayLoss(const std::vector<Ray>& rays, double fc)
        : m_fc(fc)
    {
        for (const auto& r : rays)
        {
            m_rays.emplace_back(r.a[0][0], r.delay);
        }
    }

    double computePathLoss(Hz frequency) const override
    {
        std::complex<double> sum = 0;
        for (const auto& [a, delay] : m_rays)
        {
            sum += a * std::polar(1.0, -2 * M_PI * (frequency.get() - m_fc) * delay);
        }
        return std::min(std::norm(sum), 1.0);
    }

    std::ostream& printToStream(std::ostream& stream, int, int) const override
    {
        return stream << m_rays.size() << " rays of Propagon";
    }

  private:
    double m_fc;
    std::vector<std::pair<std::complex<double>, double>> m_rays;
};

/// The same at all frequencies.
class FlatLoss : public IReceptionPathLoss
{
  public:
    explicit FlatLoss(double db)
        : m_db(db)
    {
    }

    double computePathLoss(Hz) const override
    {
        return std::min(std::pow(10.0, m_db / 10), 1.0);
    }

    std::ostream& printToStream(std::ostream& stream, int, int) const override
    {
        return stream << m_db << " dB of Propagon";
    }

  private:
    double m_db;
};

} // namespace

void
PropagonPathLoss::initialize(int stage)
{
    Module::initialize(stage);
    if (stage == INITSTAGE_LOCAL)
    {
        m_propagon = getModuleFromPar<Propagon>(par("propagonModule"), this);
        m_frequency = par("frequency");
        m_selective = par("selective");
        if (!m_propagon->client().hasChannel)
        {
            throw cRuntimeError(this, "This co-simulation has no channel: CoSimulation(channel=...) in Propagon");
        }
    }
}

std::ostream&
PropagonPathLoss::printToStream(std::ostream& stream, int, int) const
{
    return stream << "PropagonPathLoss";
}

Ptr<const IReceptionPathLoss>
PropagonPathLoss::computeReceptionPathLoss(const IRadio* receiver, const ITransmission* transmission,
                                           const IArrival* arrival) const
{
    const auto signal = dynamic_cast<const INarrowbandSignalAnalogModel*>(transmission->getAnalogModel());
    const double fc = m_frequency > 0 ? m_frequency : m_propagon->client().fc;
    if (signal && m_frequency <= 0 && std::abs(signal->getCenterFrequency().get() - fc) > 0.1 * fc)
    {
        throw cRuntimeError(this, "The signals are at %g GHz and the channel of Propagon is for %g GHz: change its "
                            "carrier frequency, or set the parameter frequency here",
                            signal->getCenterFrequency().get() / 1e9, fc / 1e9);
    }
    const auto a = m_propagon->end(transmission->getTransmitterRadio(), transmission->getTransmitterRadioId(),
                                   transmission->getStartPosition());
    const auto b = m_propagon->end(receiver, receiver->getId(), arrival->getStartPosition());
    if (m_selective)
    {
        return makeShared<RayLoss>(m_propagon->rays(a, b, m_frequency), fc);
    }
    return makeShared<FlatLoss>(m_propagon->gain(a, b, m_frequency).db);
}

double
PropagonPathLoss::computeDistancePathLoss(mps, Hz, m) const
{
    return NaN;
}

m
PropagonPathLoss::computeRange(mps, Hz, double) const
{
    return m(NaN);
}

} // namespace propagon
