document.addEventListener('DOMContentLoaded', () => {
    // --- Single Match Elements ---
    const homeSelect = document.getElementById('home-team-select');
    const awaySelect = document.getElementById('away-team-select');
    const venueSelect = document.getElementById('venue-select');
    const predictBtn = document.getElementById('predict-btn');
    const resultsPanel = document.getElementById('results');
    const winnerText = document.getElementById('predicted-winner');
    const confidenceBar = document.getElementById('confidence-bar');
    const confidenceText = document.getElementById('confidence-text');

    const probHome = document.getElementById('prob-home');
    const probAway = document.getElementById('prob-away');
    const probDraw = document.getElementById('prob-draw');

    // --- Round Simulator Elements ---
    const tabSingle = document.getElementById('tab-single');
    const tabRound = document.getElementById('tab-round');
    const viewSingle = document.getElementById('single-match-view');
    const viewRound = document.getElementById('round-simulator-view');
    const gamesList = document.getElementById('round-games-list');
    const addGameBtn = document.getElementById('add-game-btn');
    const predictRoundBtn = document.getElementById('predict-round-btn');
    const roundResults = document.getElementById('round-results');

    // Store data for dynamic rows
    let globalTeams = [];
    let globalVenues = [];

    // --- Tab Switching Logic ---
    tabSingle.addEventListener('click', () => {
        tabSingle.classList.add('active');
        tabRound.classList.remove('active');
        viewSingle.classList.remove('hidden');
        viewRound.classList.add('hidden');
    });

    tabRound.addEventListener('click', () => {
        tabRound.classList.add('active');
        tabSingle.classList.remove('active');
        viewRound.classList.remove('hidden');
        viewSingle.classList.add('hidden');
        if (gamesList.children.length === 0 && globalTeams.length > 0) {
            addGameRow(); // Add one row by default
        }
    });

    // Fetch teams
    fetch('/teams')
        .then(res => res.json())
        .then(data => {
            globalTeams = data.teams;
            data.teams.forEach(team => {
                const opt1 = new Option(team, team);
                const opt2 = new Option(team, team);
                homeSelect.add(opt1);
                awaySelect.add(opt2);
            });
            // Add row if user already clicked the tab before teams loaded
            if (tabRound.classList.contains('active') && gamesList.children.length === 0) {
                addGameRow();
            }
        });

    // Fetch venues
    fetch('/venues')
        .then(res => res.json())
        .then(data => {
            globalVenues = data.venues;
            data.venues.forEach(venue => {
                const opt = new Option(venue, venue);
                venueSelect.add(opt);
            });
        });

    // Map teams to their primary stadiums
    const teamVenueMap = {
        'Brisbane Broncos': 'Suncorp Stadium', 'Canberra Raiders': 'GIO Stadium',
        'Canterbury-Bankstown Bulldogs': 'Accor Stadium', 'Cronulla-Sutherland Sharks': 'Sharks Stadium',
        'Dolphins': 'Suncorp Stadium', 'Gold Coast Titans': 'Cbus Super Stadium',
        'Manly-Warringah Sea Eagles': '4 Pines Park (Brookvale Oval)', 'Melbourne Storm': 'AAMI Park',
        'Newcastle Knights': 'McDonald Jones Stadium', 'New Zealand Warriors': 'Go Media Stadium',
        'North Queensland Cowboys': 'QCB Stadium', 'Parramatta Eels': 'CommBank Stadium',
        'Penrith Panthers': 'BlueBet Stadium', 'South Sydney Rabbitohs': 'Accor Stadium',
        'St George Illawarra Dragons': 'WIN Stadium', 'Sydney Roosters': 'Allianz Stadium',
        'Wests Tigers': 'Leichhardt Oval'
    };

    homeSelect.addEventListener('change', () => {
        const primaryVenue = teamVenueMap[homeSelect.value];
        if (primaryVenue) {
            venueSelect.value = primaryVenue;
        }
    });

    predictBtn.addEventListener('click', async () => {
        const home = homeSelect.value;
        const away = awaySelect.value;
        const venue = venueSelect.value;
        const homeOdds = document.getElementById('home-odds').value || 1.90;
        const awayOdds = document.getElementById('away-odds').value || 1.90;

        if (!home || !away || home === away) {
            alert("Please select two different teams.");
            return;
        }

        predictBtn.textContent = "ANALYZING MARKET...";
        predictBtn.disabled = true;

        try {
            const res = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    home_team: home,
                    away_team: away,
                    home_odds: parseFloat(homeOdds),
                    away_odds: parseFloat(awayOdds),
                    venue: venue
                })
            });

            const data = await res.json();

            if (data.detail) throw new Error(data.detail);

            // Update UI
            resultsPanel.classList.remove('hidden');
            winnerText.textContent = data.prediction;

            const confPercent = (data.confidence * 100).toFixed(1);
            confidenceBar.style.width = confPercent + '%';
            confidenceText.textContent = `Confidence: ${confPercent}%`;

            probHome.textContent = (data.probabilities.home_win * 100).toFixed(1) + '%';
            probAway.textContent = (data.probabilities.away_win * 100).toFixed(1) + '%';
            probDraw.textContent = (data.probabilities.draw * 100).toFixed(1) + '%';

            // Update Intelligence Insights
            const insights = document.getElementById('insights-panel');
            insights.classList.remove('hidden');

            document.getElementById('insight-home-off').textContent = data.insights.home_form.scored.toFixed(1);
            document.getElementById('insight-home-def').textContent = data.insights.home_form.conceded.toFixed(1);
            document.getElementById('insight-away-off').textContent = data.insights.away_form.scored.toFixed(1);
            document.getElementById('insight-away-def').textContent = data.insights.away_form.conceded.toFixed(1);

            // Format H2H Win Rate as a percentage capped between 0 and 100
            const h2hRate = Math.min(100, Math.max(0, data.insights.h2h_win_rate * 100));
            document.getElementById('insight-h2h').textContent = h2hRate.toFixed(1) + "%";

            // Phase 2: Total Points
            const totalPts = data.projected_total_points;
            if (totalPts) {
                document.getElementById('insight-total-points').textContent = totalPts.toFixed(1);
            }

            // Scroll to results
            resultsPanel.scrollIntoView({ behavior: 'smooth' });

        } catch (err) {
            alert("Error: " + err.message);
        } finally {
            predictBtn.textContent = "GENERATE PREDICTION";
            predictBtn.disabled = false;
        }
    });

    // Logo Update Logic
    const updateLogo = (select, imgId) => {
        const team = select.value;
        if (!team) return;

        // Match the Python script sanitization for official badges
        const safeName = team.toLowerCase()
            .replace(/[^a-z0-9]/g, '_')
            .replace(/_+/g, '_')
            .replace(/^_|_$/g, '');

        const filename = `${safeName}.svg`;
        const img = document.getElementById(imgId);
        img.src = `/static/assets/logos/${filename}`;

        // Error handling for missing logos
        img.onerror = () => {
            img.src = '/static/assets/logos/placeholder.png';
        };
    };

    homeSelect.addEventListener('change', () => updateLogo(homeSelect, 'home-logo-img'));
    awaySelect.addEventListener('change', () => updateLogo(awaySelect, 'away-logo-img'));

    // --- Round Simulator Logic ---
    function addGameRow() {
        if (gamesList.children.length >= 8) {
            alert("Maximum 8 games per round simulator.");
            return;
        }

        const row = document.createElement('div');
        row.className = 'game-row';

        let teamOptions = `<option value="" disabled selected>Select Team</option>`;
        globalTeams.forEach(t => teamOptions += `<option value="${t}">${t}</option>`);

        let venueOptions = `<option value="" disabled selected>Select Venue (Optional)</option>`;
        globalVenues.forEach(v => venueOptions += `<option value="${v}">${v}</option>`);

        row.innerHTML = `
            <select class="rs-home">${teamOptions}</select>
            <span class="row-vs">VS</span>
            <select class="rs-away">${teamOptions}</select>
            <button class="remove-game-btn" title="Remove Match">×</button>
            <div style="grid-column: 1 / -1; display:flex; gap:10px;">
                <input type="number" class="rs-home-odds" step="0.01" min="1.01" placeholder="Home Odds (2.00)" style="flex:1; padding:0.5rem; border-radius:4px; font-family:'Rajdhani'">
                <input type="number" class="rs-away-odds" step="0.01" min="1.01" placeholder="Away Odds (2.00)" style="flex:1; padding:0.5rem; border-radius:4px; font-family:'Rajdhani'">
                <select class="rs-venue" style="flex:2;">${venueOptions}</select>
            </div>
        `;

        // Update venue when home team changes
        const homeSel = row.querySelector('.rs-home');
        const venueSel = row.querySelector('.rs-venue');
        homeSel.addEventListener('change', () => {
            if (teamVenueMap[homeSel.value]) {
                venueSel.value = teamVenueMap[homeSel.value];
            }
        });

        row.querySelector('.remove-game-btn').addEventListener('click', () => {
            row.remove();
        });

        gamesList.appendChild(row);
    }

    addGameBtn.addEventListener('click', addGameRow);

    predictRoundBtn.addEventListener('click', async () => {
        const rows = document.querySelectorAll('.game-row');
        if (rows.length === 0) return;

        const games = [];
        for (let row of rows) {
            const h = row.querySelector('.rs-home').value;
            const a = row.querySelector('.rs-away').value;
            if (!h || !a || h === a) {
                alert("Please ensure all rows have two distinct teams selected.");
                return;
            }
            const ho = row.querySelector('.rs-home-odds').value || 2.0;
            const ao = row.querySelector('.rs-away-odds').value || 2.0;
            const v = row.querySelector('.rs-venue').value || null;

            games.push({
                home_team: h,
                away_team: a,
                home_odds: parseFloat(ho),
                away_odds: parseFloat(ao),
                venue: v
            });
        }

        predictRoundBtn.textContent = "SIMULATING...";
        predictRoundBtn.disabled = true;

        try {
            const res = await fetch('/predict_round', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ games })
            });
            const data = await res.json();

            if (data.detail) throw new Error(data.detail);

            renderRoundResults(data.round_predictions);

        } catch (err) {
            alert("Error: " + err.message);
        } finally {
            predictRoundBtn.textContent = "SIMULATE ROUND";
            predictRoundBtn.disabled = false;
        }
    });

    function renderRoundResults(predictions) {
        roundResults.classList.remove('hidden');
        let html = `
            <table>
                <thead>
                    <tr>
                        <th>Matchup</th>
                        <th>Predicted Winner</th>
                        <th>Confidence</th>
                        <th>Proj. Total Pts</th>
                        <th>Value Edge</th>
                    </tr>
                </thead>
                <tbody>
        `;

        predictions.forEach(p => {
            if (p.error) {
                html += `<tr><td colspan="5" style="color:red;">Error processing ${p.game}: ${p.error}</td></tr>`;
                return;
            }

            // Simple Value calc: (Confidence - Implied Prob)
            // Implied Prob = 1 / Odds
            let impliedHome = 1 / p.home_odds;
            let impliedAway = 1 / p.away_odds;
            let impliedSelected = p.prediction === 'Home Win' ? impliedHome : impliedAway;
            let edge = (p.confidence - impliedSelected) * 100;
            let edgeText = edge > 0 ? `<span style="color:#00ff00;">+${edge.toFixed(1)}%</span>` : `<span style="color:#ff4444;">${edge.toFixed(1)}%</span>`;

            html += `
                <tr>
                    <td>${p.game}</td>
                    <td class="pred-winner">${p.prediction}</td>
                    <td class="pred-conf">${(p.confidence * 100).toFixed(1)}%</td>
                    <td class="neon-blue" style="font-weight:bold;">${p.projected_total_points.toFixed(1)}</td>
                    <td>${edgeText}</td>
                </tr>
            `;
        });

        html += `</tbody></table>`;
        roundResults.innerHTML = html;
        roundResults.scrollIntoView({ behavior: 'smooth' });
    }
});
